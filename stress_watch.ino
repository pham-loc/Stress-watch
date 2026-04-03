// ================================================================
// Stress Watch Firmware — ESP32-S3 (Blynk WiFi Version)
// Hardware: MAX30105 + OLED SSD1306 + Vibration Motor + Button
// Architecture: FreeRTOS dual-core
//   Core 0 → samplingTask   (PPG thu tín hiệu 64Hz)
//   Core 1 → processingTask (Lọc + HRV + SVM + UI)
// ================================================================

// ── BLYNK CONFIG (Điền thông tin của bạn vào đây) ───────────
#define BLYNK_TEMPLATE_ID "TMPL6NJwyfJOj"
#define BLYNK_TEMPLATE_NAME "Stress Watch"
#define BLYNK_AUTH_TOKEN "R28fmEvL76gLiuTIH1byhqWlUDOzJKVn"
#define BLYNK_PRINT Serial

#include <WiFi.h>
#include <BlynkSimpleEsp32.h>
#include <Wire.h>
#include "MAX30105.h"           
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "arduinoFFT.h"
#include <time.h>               

// ── WiFi & NTP Settings ──────────────────────────────────────
const char* ssid = "Dawn";
const char* pass = "Breakingdawn";

const char* ntpServer = "pool.ntp.org";
const long  gmtOffset_sec = 7 * 3600; // GMT+7 cho Việt Nam
const int   daylightOffset_sec = 0;

// ── Pin Definitions ─────────────────────────────────────────
#define PIN_VIBRATION   4       
#define PIN_BUTTON      1       
#define I2C_SDA         8
#define I2C_SCL         9

// ── OLED ─────────────────────────────────────────────────────
#define SCREEN_W        128
#define SCREEN_H        64
#define OLED_ADDR       0x3C
#define SCREEN_TIMEOUT  15000UL   

// ── Sampling & Signal Processing ────────────────────────────
#define SAMPLE_RATE     64        
#define WINDOW_SEC      360       
#define SLIDE_SEC       30        
#define WINDOW_N        (SAMPLE_RATE * WINDOW_SEC)   
#define SLIDE_N         (SAMPLE_RATE * SLIDE_SEC)    
#define FFT_N           512       

struct HRVFeats {
    float HRM;          
    float HRSD;         
    float MNN;          
    float pNN50;        
    float totalPower;   
    float approxEn;     
    float D2;           
    bool  valid;
};

// ── SVM Model ────────────────────────────────────────────────
const float SVM_W[7]    = {2.735278f, -0.914906f, -1.136450f, 2.745088f, -0.009097f, -0.306269f, 0.108420f};
const float SVM_BIAS    = -2.485072f;
const float SVM_MEAN[7] = {83.737893f, 25.391880f, 789.005546f, 69.223782f, 2572817.800400f, 0.418667f, -0.314272f};
const float SVM_STD[7]  = {11.898293f, 6.600841f, 97.075105f, 13.992050f, 1147242.064404f, 0.142909f, 0.050149f};

// ── Objects ───────────────────────────────────────────────────
MAX30105              sensor;
Adafruit_SSD1306      oled(SCREEN_W, SCREEN_H, &Wire, -1);
ArduinoFFT<float>     FFT;

// ── Shared State ─────────────────────────────────────────────
enum ScreenState { SCR_OFF, SCR_CLOCK, SCR_STRESS, SCR_NORMAL };
volatile ScreenState  scrState   = SCR_OFF;
volatile unsigned long scrOnAt   = 0;
volatile bool         btnEvent   = false;
volatile bool         stressNow  = false;
float                 lastHR     = 0.0f;
float                 lastHRV    = 0.0f;

float* ppgBuf     = nullptr;
volatile uint32_t     writeIdx   = 0;
volatile uint32_t     totalN     = 0;

SemaphoreHandle_t     i2cMtx;
SemaphoreHandle_t     stateMtx;
TaskHandle_t          samplingHandle;
TaskHandle_t          procHandle;

// ================================================================
// WiFi & Blynk Connection
// ================================================================
void setupNetwork() {
    Serial.print("[WiFi] Connecting to ");
    Serial.println(ssid);
    
    WiFi.begin(ssid, pass);
    int attempts = 0;
    while (WiFi.status() != WL_CONNECTED && attempts < 20) {
        delay(500);
        Serial.print(".");
        attempts++;
    }
    
    if (WiFi.status() == WL_CONNECTED) {
        Serial.println("\n[WiFi] Connected!");
        // Đồng bộ thời gian
        configTime(gmtOffset_sec, daylightOffset_sec, ntpServer);
        Serial.println("[NTP] Time synchronized via Internet");
        
        // Khởi tạo Blynk nhưng không block chương trình nếu mất mạng
        Blynk.config(BLYNK_AUTH_TOKEN);
        Blynk.connect();
    } else {
        Serial.println("\n[WiFi] Failed to connect. Running offline.");
    }
}

void blynkSend(bool stress, const HRVFeats& f) {
    if (!Blynk.connected()) return;

    // Đẩy dữ liệu lên Blynk App (Bạn có thể gán V1, V2 vào biểu đồ trên App)
    Blynk.virtualWrite(V1, f.HRM);
    Blynk.virtualWrite(V2, f.MNN);

    // Phát sự kiện cảnh báo
    if (stress) {
        // "stress_alert" là mã sự kiện (Event Code) cần định nghĩa trên web Blynk Console
        Blynk.logEvent("stress_alert", "Cơ thể bạn đang căng thẳng, hãy hít thở nhé!");
    }
}

// ================================================================
// Button ISR
// ================================================================
void IRAM_ATTR onButton() { btnEvent = true; }

// ================================================================
// Signal Filtering
// ================================================================
float bandpass(float x) {
    static float x1=0,x2=0,y1=0,y2=0;
    const float b0=0.0675f, b2=-0.0675f, a1=-1.782f, a2=0.865f;
    float y = b0*x + b2*x2 - a1*y1 - a2*y2;
    x2=x1; x1=x; y2=y1; y1=y;
    return y;
}

float movAvg(float x) {
    static float b[3]={};
    static uint8_t i=0;
    b[i%3]=x; i++;
    return (b[0]+b[1]+b[2])/3.0f;
}

float kalman(float z) {
    static float est=0, pe=1.0f;
    const float Q=0.01f, R=0.1f;
    float kg = pe/(pe+R);
    est += kg*(z-est);
    pe  = (1-kg)*pe + Q;
    return est;
}

void hanning(float* d, int n) {
    for (int i=0; i<n; i++)
        d[i] *= 0.5f*(1.0f - cosf(2.0f*PI*i/(n-1)));
}

int detectPeaks(const float* d, int n, int* out, int maxOut) {
    float avg = 0;
    for (int i=0; i<n; i++) avg += d[i];
    avg /= n;

    int cnt = 0;
    const int minGap = SAMPLE_RATE/3;  
    int last = -minGap;

    for (int i=1; i<n-1 && cnt<maxOut; i++) {
        if (d[i]>d[i-1] && d[i]>d[i+1] && d[i]>avg && (i-last)>=minGap) {
            out[cnt++] = i;
            last = i;
        }
    }
    return cnt;
}

// ================================================================
// HRV Feature Extraction 
// ================================================================
static int   peaks[700];
static float nn[699];
static float vR[FFT_N], vI[FFT_N];

HRVFeats extractFeatures(const float* win, int n) {
    HRVFeats f = {};

    int np = detectPeaks(win, n, peaks, 700);
    if (np < 5) { f.valid = false; return f; }

    float refinedPeaks[700];
    for(int k = 0; k < np; k++) {
        int i = peaks[k];
        if (i > 0 && i < n - 1) {
            float y1 = win[i-1];
            float y2 = win[i];
            float y3 = win[i+1];
            float delta = 0.5f * (y1 - y3) / (y1 - 2.0f*y2 + y3 + 1e-6f);
            refinedPeaks[k] = (float)i + delta;
        } else {
            refinedPeaks[k] = (float)i;
        }
    }

    int nnN = np - 1;
    for (int i=0; i<nnN; i++)
        nn[i] = (refinedPeaks[i+1] - refinedPeaks[i]) * (1000.0f/SAMPLE_RATE);

    float s=0;
    for (int i=0; i<nnN; i++) s += nn[i];
    f.MNN = s/nnN;

    f.HRM = (f.MNN > 0) ? 60000.0f/f.MNN : 0;

    float hs=0, hs2=0;
    for (int i=0; i<nnN; i++) {
        float hr = 60000.0f/nn[i];
        hs += hr; hs2 += hr*hr;
    }
    float hm = hs/nnN;
    f.HRSD = sqrtf(fmaxf(hs2/nnN - hm*hm, 0));

    int n50=0;
    for (int i=0; i<nnN-1; i++)
        if (fabsf(nn[i+1]-nn[i]) > 50.0f) n50++;
    f.pNN50 = (nnN>1) ? 100.0f*n50/(nnN-1) : 0;

    int use = min(nnN, FFT_N);
    for (int i=0; i<FFT_N; i++) {
        vR[i] = (i<use) ? nn[i]-f.MNN : 0;
        vI[i] = 0;
    }
    
    FFT.windowing(vR, FFT_N, FFTWindow::Hann, FFTDirection::Forward);
    FFT.compute(vR, vI, FFT_N, FFTDirection::Forward);
    FFT.complexToMagnitude(vR, vI, FFT_N);
    
    f.totalPower = 0;
    for (int i=1; i<FFT_N/2; i++) f.totalPower += vR[i]*vR[i];

    float r = 0.2f * f.HRSD;
    int N = min(nnN, 60);
    float phi0=0, phi1=0;
    for (int i=0; i<N-2; i++) {
        int c0=0, c1=0;
        for (int j=0; j<N-2; j++) {
            bool m0 = (fabsf(nn[i]-nn[j])<r && fabsf(nn[i+1]-nn[j+1])<r);
            if (m0) { c0++;
                if (fabsf(nn[i+2]-nn[j+2])<r) c1++;
            }
        }
        if (c0>0) phi0 += logf((float)c0/(N-2));
        if (c1>0) phi1 += logf((float)c1/(N-2));
    }
    f.approxEn = (N>2) ? (phi0-phi1)/(N-2) : 0;
    if (!isfinite(f.approxEn)) f.approxEn = 0;

    float corr=0, tot=(float)N*(N-1)/2.0f;
    float sc = r*2.0f;
    for (int i=0; i<N; i++)
        for (int j=i+1; j<N; j++)
            if (fabsf(nn[i]-nn[j])<sc) corr++;
    f.D2 = (tot>0 && corr>0) ? logf(corr/tot)/logf(sc+1e-6f) : 0;

    f.valid = true;
    return f;
}

bool predictStress(const HRVFeats& f) {
    if (!f.valid) return false;
    const float feats[7] = {
        f.HRM, f.HRSD, f.MNN, f.pNN50,
        f.totalPower, f.approxEn, f.D2
    };
    float score = SVM_BIAS;
    for (int i=0; i<7; i++) {
        float norm = (feats[i]-SVM_MEAN[i]) / (SVM_STD[i]+1e-8f);
        score += SVM_W[i] * norm;
    }
    return score > 0.0f;
}

// ================================================================
// OLED Display Helpers
// ================================================================
void oledClock() {
    time_t now_time = time(nullptr);
    struct tm* t = localtime(&now_time);
    
    xSemaphoreTake(i2cMtx, portMAX_DELAY);
    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);

    const char* days[] = {"SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"};
    const char* months[] = {"", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};

    oled.setTextSize(2); 
    oled.setCursor(5, 12);
    oled.print(days[t->tm_wday]);

    oled.setCursor(58, 5);
    oled.setTextSize(3);
    if(t->tm_mday < 10) oled.print("0");
    oled.print(t->tm_mday);

    oled.setTextSize(1);
    oled.setCursor(100, 9); 
    oled.print(months[t->tm_mon + 1]);
    oled.setCursor(100, 18); 
    oled.print(t->tm_year + 1900); 

    oled.setTextSize(3);
    oled.setCursor(5, 34);
    if(t->tm_hour < 10) oled.print("0");
    oled.print(t->tm_hour);
    oled.print(":");
    if(t->tm_min < 10) oled.print("0");
    oled.print(t->tm_min);

    oled.setTextSize(2);
    oled.setCursor(100, 34); 
    if(t->tm_sec < 10) oled.print("0");
    oled.print(t->tm_sec);
    
    oled.fillRect(0, 61, map(t->tm_sec, 0, 61, 0, 128), 4, SSD1306_WHITE);

    oled.display();
    xSemaphoreGive(i2cMtx);
}

void oledStress(float hr, float hrv) {
    xSemaphoreTake(i2cMtx, portMAX_DELAY);
    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);

    oled.drawRoundRect(0,0,128,64,4, SSD1306_WHITE);
    oled.setTextSize(1);
    oled.setCursor(34, 4);
    oled.print("STRESS DETECTED");
    oled.drawLine(0,14,128,14, SSD1306_WHITE);

    oled.setCursor(4, 18);
    oled.print("HR:  "); oled.print((int)hr); oled.print(" bpm");

    oled.setCursor(4, 29);
    oled.print("HRV: "); oled.print((int)hrv); oled.print(" ms");

    oled.drawLine(0,41,128,41, SSD1306_WHITE);
    oled.setCursor(12, 46);
    oled.print("Hay nghi ngoi nhe :)");

    oled.display();
    xSemaphoreGive(i2cMtx);
}

void oledNormal(float hr) {
    xSemaphoreTake(i2cMtx, portMAX_DELAY);
    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);

    oled.setTextSize(1);
    oled.setCursor(28, 2); oled.print("STRESS WATCH");
    oled.drawLine(0,12,128,12, SSD1306_WHITE);

    oled.setTextSize(2);
    oled.setCursor(8, 20); oled.print((int)hr);
    oled.setTextSize(1);
    oled.setCursor(52, 26); oled.print("bpm");

    oled.drawLine(0,46,128,46, SSD1306_WHITE);
    oled.setTextSize(1);
    oled.setCursor(16, 52); oled.print("Trang thai: OK");

    oled.display();
    xSemaphoreGive(i2cMtx);
}

void oledOff() {
    xSemaphoreTake(i2cMtx, portMAX_DELAY);
    oled.clearDisplay();
    oled.display();
    xSemaphoreGive(i2cMtx);
}

void buzzStress() {
    for (int i=0; i<3; i++) {
        digitalWrite(PIN_VIBRATION, HIGH);
        vTaskDelay(pdMS_TO_TICKS(250));
        digitalWrite(PIN_VIBRATION, LOW);
        if (i<2) vTaskDelay(pdMS_TO_TICKS(150));
    }
}

// ================================================================
// Tasks
// ================================================================
void samplingTask(void*) {
    TickType_t wake = xTaskGetTickCount();
    const TickType_t period = pdMS_TO_TICKS(1000/SAMPLE_RATE);

    for (;;) {
        xSemaphoreTake(i2cMtx, portMAX_DELAY);
        float raw = (float)sensor.getIR();
        xSemaphoreGive(i2cMtx);

        raw = bandpass(raw);
        raw = movAvg(raw);
        raw = kalman(raw);

        ppgBuf[writeIdx % WINDOW_N] = raw;
        writeIdx++;
        totalN++;

        vTaskDelayUntil(&wake, period);
    }
}

static float winBuf[WINDOW_N];  

void processingTask(void*) {
    bool lastStress    = false;
    bool firstWindow   = true;
    uint32_t lastSlide = 0;

    for (;;) {
        if (btnEvent) {
            btnEvent = false;
            scrState = SCR_CLOCK;
            scrOnAt  = millis();
            oledClock();
        }

        if (scrState == SCR_CLOCK || scrState == SCR_NORMAL) {
            if (millis()-scrOnAt > SCREEN_TIMEOUT) {
                scrState = SCR_OFF;
                oledOff();
            } else if (scrState == SCR_CLOCK) {
                oledClock();
                vTaskDelay(pdMS_TO_TICKS(1000));
                continue;
            }
        }

        bool doProcess = false;
        if (totalN >= WINDOW_N) {
            if (firstWindow) { doProcess = true; firstWindow = false; }
            else if (totalN - lastSlide >= SLIDE_N) doProcess = true;
        }

        if (doProcess) {
            lastSlide = totalN;

            uint32_t start = (writeIdx >= WINDOW_N) ? (writeIdx-WINDOW_N) : 0;
            for (int i=0; i<WINDOW_N; i++)
                winBuf[i] = ppgBuf[(start+i) % WINDOW_N];

            hanning(winBuf, WINDOW_N);
            HRVFeats feats = extractFeatures(winBuf, WINDOW_N);

            if (feats.valid) {
                lastHR  = feats.HRM;
                lastHRV = feats.MNN;
                bool stress = predictStress(feats);

                Serial.printf("[ML] HR=%.1f HRSD=%.1f MNN=%.1f pNN50=%.1f AE=%.3f Stress=%s\n",
                    feats.HRM, feats.HRSD, feats.MNN, feats.pNN50, feats.approxEn,
                    stress?"YES":"NO");

                blynkSend(stress, feats);

                if (stress && !lastStress) {
                    stressNow = true;
                    buzzStress();
                    scrState  = SCR_STRESS;
                    scrOnAt   = millis() + 30000; 
                    oledStress(feats.HRM, feats.MNN);
                }
                
                if (!stress && lastStress && scrState==SCR_STRESS) {
                    stressNow = false;
                    scrState  = SCR_OFF;
                    oledOff();
                }
                lastStress = stress;
            }
        }

        esp_sleep_enable_timer_wakeup(500 * 1000); 
        esp_light_sleep_start();
    }
}

// ================================================================
// Setup
// ================================================================
void setup() {
    Serial.begin(115200);
    Serial.println("\n[BOOT] Stress Watch v1.0 (WiFi Version)");
    setCpuFrequencyMhz(80);   
    
    ppgBuf = (float*)ps_malloc(WINDOW_N * sizeof(float));
    if (!ppgBuf) {
        Serial.println("[ERR] PSRAM alloc failed! Restarting...");
        delay(1000); ESP.restart();
    }
    
    pinMode(PIN_VIBRATION, OUTPUT);
    digitalWrite(PIN_VIBRATION, LOW);
    pinMode(PIN_BUTTON, INPUT_PULLUP);
    attachInterrupt(PIN_BUTTON, onButton, FALLING);

    Wire.begin(I2C_SDA, I2C_SCL);
    Wire.setClock(400000);
    i2cMtx = xSemaphoreCreateMutex();
    stateMtx = xSemaphoreCreateMutex();

    if (oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
        oled.clearDisplay();
        oled.setTextColor(SSD1306_WHITE);
        oled.setTextSize(1);
        oled.setCursor(16, 20); oled.print("  Stress Watch");
        oled.setCursor(28, 36); oled.print("Khoi dong...");
        oled.display();
    }

    if (sensor.begin(Wire, I2C_SPEED_FAST)) {
        sensor.setup(25, 4, 2, 100, 411, 4096);
        sensor.setPulseAmplitudeRed(0x1F);
        sensor.setPulseAmplitudeIR(0x1F);
    }

    setupNetwork();
    delay(2000);
    oledOff();

    xTaskCreatePinnedToCore(samplingTask,   "Sample", 4096,  nullptr, 3, &samplingHandle, 0);
    xTaskCreatePinnedToCore(processingTask, "Proc",   32768, nullptr, 1, &procHandle,     1);
}

void loop() {
    // Duy trì kết nối Blynk liên tục trên Core 1
    if (WiFi.status() == WL_CONNECTED) {
        Blynk.run();
    }
    vTaskDelay(pdMS_TO_TICKS(20)); // Nhường CPU để tránh Watchdog Timer reset
}