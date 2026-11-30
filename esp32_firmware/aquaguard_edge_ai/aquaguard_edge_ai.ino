/*
 * Aquaguard Edge AI Firmware - ESP32 DevKit V1
 *
 * Runs on-device TinyML water potability & contamination classification
 * using a quantized/float32 7->16->12->4 MLP in aquaguard_edge_model.h.
 *
 * Local Edge Indicators (Works Offline):
 *   Even if Wi-Fi or Firebase RTDB is unreachable, the ESP32 classifies
 *   water quality locally in < 200 microseconds, displays live readings
 *   and Edge AI status on the 16x2 I2C LCD, and drives Green/Red LEDs.
 *   (The water pump/motor runs directly from the wall plug point and is
 *   monitored via the YF-S201 flow sensor on GPIO 27.)
 */

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <esp_timer.h>

#include "aquaguard_edge_model.h"

// ---------------- USER CONFIGURATION ----------------
#define WIFI_SSID       "chaaru"
#define WIFI_PASSWORD   "123456789"
#define DATABASE_URL    "https://iot-project-95a7a-default-rtdb.firebaseio.com"
#define DEVICE_PATH     "/devices/aquaguard.json"
#define HISTORY_PATH    "/devices/aquaguard_history.json"
// Optional: if your RTDB rules require auth, append ?auth=YOUR_DATABASE_SECRET to paths
// ----------------------------------------------------

// Hardware Pins (aligned with Aquaguard Dashboard Diagnostics)
constexpr int PH_PIN          = 34;  // Analog ADC1_CH6
constexpr int TDS_PIN         = 35;  // Analog ADC1_CH7
constexpr int FLOW_PIN        = 27;  // YF-S201 Hall-effect pulse interrupt
constexpr int LCD_SDA_PIN     = 21;  // 16x2 I2C LCD SDA
constexpr int LCD_SCL_PIN     = 22;  // 16x2 I2C LCD SCL
constexpr int GREEN_LED_PIN   = 26;  // Green LED (Safe / Marginal indicator)
constexpr int RED_LED_PIN     = 33;  // Red LED (Marginal / Contaminated / Fault)
constexpr int BUZZER_PIN      = 25;  // Optional local piezoelectric alarm
constexpr int STATUS_LED_PIN  = 2;   // ESP32 built-in LED

// Change 0x27 to 0x3F if your I2C LCD backpack uses address 0x3F
LiquidCrystal_I2C lcd(0x27, 16, 2);

// Calibration Constants (calibrated from measured probe voltage ~2.18V at neutral tap water)
constexpr float ADC_VREF       = 3.3f;
constexpr float ADC_MAX        = 4095.0f;
constexpr float PH_NEUTRAL_V   = 2.18f;  // Voltage at pH 7.0
constexpr float PH_SLOPE       = -5.70f; // pH units per Volt delta
constexpr float WATER_TEMP_C   = 25.0f;
constexpr float YFS201_FACTOR  = 7.5f;   // Hz = 7.5 * FlowRate (L/min)

constexpr unsigned long SAMPLE_INTERVAL_MS  = 2000;
constexpr unsigned long HISTORY_INTERVAL_MS = 10000; // Persist history snapshot every 10s
constexpr unsigned long WIFI_RETRY_MS       = 15000;

volatile uint32_t flowPulseCount = 0;
volatile int64_t lastFlowPulseUs = 0;
unsigned long lastSampleMs = 0;
unsigned long lastHistoryMs = 0;
unsigned long lastWifiAttemptMs = 0;
bool wasWifiConnected = false;
int lastHistoryClass = -1;

float totalLiters = 0.0f;
float prevPh = 7.0f;
float prevTds = 100.0f;
bool hasPrevSample = false;

void IRAM_ATTR onFlowPulse() {
  int64_t nowUs = esp_timer_get_time();
  if (nowUs - lastFlowPulseUs >= 2500) { // Reject EMI/bounce above 400 Hz (YF-S201 max ~225 Hz)
    flowPulseCount++;
    lastFlowPulseUs = nowUs;
  }
}

float readAveragedVoltage(int pin, int samples = 16) {
  uint32_t acc = 0;
  for (int i = 0; i < samples; i++) {
    acc += analogRead(pin);
    delayMicroseconds(250);
  }
  return (static_cast<float>(acc) / samples) * (ADC_VREF / ADC_MAX);
}

float voltageToPh(float voltage) {
  float ph = 7.0f + (voltage - PH_NEUTRAL_V) * PH_SLOPE;
  if (ph < 0.0f) return 0.0f;
  if (ph > 14.0f) return 14.0f;
  return ph;
}

float voltageToTds(float voltage, float tempC) {
  float compCoeff = 1.0f + 0.02f * (tempC - 25.0f);
  float compV = voltage / compCoeff;
  float tds = (133.42f * compV * compV * compV
             - 255.86f * compV * compV
             + 857.39f * compV) * 0.5f;
  return (tds < 0.0f) ? 0.0f : tds;
}

bool sendFirebaseJson(const char* path, const char* method, const char* jsonPayload) {
  WiFiClientSecure client;
  client.setInsecure(); // Skip root CA bundle for RTDB TLS

  HTTPClient http;
  String url = String(DATABASE_URL) + String(path);
  if (!http.begin(client, url)) {
    Serial.println("[Firebase] HTTP begin failed");
    return false;
  }

  http.addHeader("Content-Type", "application/json");
  http.setTimeout(4000);
  int httpCode = (strcmp(method, "POST") == 0) ? http.POST(jsonPayload) : http.PUT(jsonPayload);
  if (httpCode > 0 && httpCode < 300) {
    http.end();
    return true;
  }

  Serial.printf("[Firebase] %s %s error HTTP %d: %s\n", method, path, httpCode, http.errorToString(httpCode).c_str());
  http.end();
  return false;
}

void applyLocalEdgeIndicators(const AquaguardEdgeResult& edge, bool& greenLedOn, bool& redLedOn) {
  // Class 0 (Safe)         -> Green ON,  Red OFF
  // Class 1 (Marginal)     -> Green ON,  Red ON  (warning state)
  // Class 2 (Contaminated) -> Green OFF, Red ON  (+ optional buzzer)
  // Class 3 (Sensor Fault) -> Green OFF, Red ON  (+ optional buzzer)
  greenLedOn = (edge.predictedClass == 0 || edge.predictedClass == 1);
  redLedOn   = (edge.predictedClass >= 1);
  bool soundAlarm = (edge.predictedClass == 2 || edge.predictedClass == 3);

  digitalWrite(GREEN_LED_PIN, greenLedOn ? HIGH : LOW);
  digitalWrite(RED_LED_PIN, redLedOn ? HIGH : LOW);
  digitalWrite(BUZZER_PIN, soundAlarm ? HIGH : LOW);
  digitalWrite(STATUS_LED_PIN, (edge.predictedClass == 0) ? HIGH : LOW);
}

void updateLcdDisplay(float ph, float tds, float flowRate, const AquaguardEdgeResult& edge) {
  char line1[17];
  char line2[17];

  snprintf(line1, sizeof(line1), "pH:%4.2f TDS:%4.0f", ph, tds);

  const char* tag = "SAFE  ";
  if (edge.predictedClass == 1) tag = "MARG  ";
  else if (edge.predictedClass == 2) tag = "CONTAM";
  else if (edge.predictedClass == 3) tag = "FAULT ";

  int confPct = static_cast<int>(roundf(edge.confidence * 100.0f));
  if (edge.predictedClass == 3) {
    snprintf(line2, sizeof(line2), "%s%3d%% CHK", tag, confPct);
  } else {
    snprintf(line2, sizeof(line2), "%s%3d%% %3.1fL", tag, confPct, flowRate);
  }

  lcd.setCursor(0, 0);
  lcd.print("                ");
  lcd.setCursor(0, 0);
  lcd.print(line1);

  lcd.setCursor(0, 1);
  lcd.print("                ");
  lcd.setCursor(0, 1);
  lcd.print(line2);
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);

  Wire.begin(LCD_SDA_PIN, LCD_SCL_PIN);
  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("AQUAGUARD EDGEAI");
  lcd.setCursor(0, 1);
  lcd.print("Initializing... ");

  pinMode(FLOW_PIN, INPUT_PULLUP);
  pinMode(GREEN_LED_PIN, OUTPUT);
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(STATUS_LED_PIN, OUTPUT);

  digitalWrite(GREEN_LED_PIN, LOW);
  digitalWrite(RED_LED_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);

  attachInterrupt(digitalPinToInterrupt(FLOW_PIN), onFlowPulse, FALLING);

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.persistent(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("[Aquaguard] Connecting to Wi-Fi");
  unsigned long startWait = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startWait < 10000) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    wasWifiConnected = true;
    Serial.print("[Aquaguard] Connected IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.printf("[Aquaguard] Wi-Fi offline (status=%d); running in autonomous Edge AI mode.\n", WiFi.status());
  }

  lastSampleMs = millis();
}

void loop() {
  unsigned long now = millis();

  // Only retry Wi-Fi cleanly if connection actually failed/dropped (never while STA is already connecting)
  wl_status_t wifiStatus = WiFi.status();
  if (wifiStatus != WL_CONNECTED) {
    wasWifiConnected = false;
    if (now - lastWifiAttemptMs >= WIFI_RETRY_MS) {
      lastWifiAttemptMs = now;
      if (wifiStatus == WL_CONNECT_FAILED || wifiStatus == WL_NO_SSID_AVAIL || wifiStatus == WL_CONNECTION_LOST) {
        Serial.printf("[WiFi] Retrying SSID \"%s\" (prev status=%d)...\n", WIFI_SSID, wifiStatus);
        WiFi.disconnect(false);
        WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      }
    }
  } else if (!wasWifiConnected) {
    wasWifiConnected = true;
    Serial.print("[Aquaguard] Wi-Fi Connected IP: ");
    Serial.println(WiFi.localIP());
  }

  if (now - lastSampleMs < SAMPLE_INTERVAL_MS) {
    return;
  }

  float elapsedSec = (now - lastSampleMs) / 1000.0f;
  lastSampleMs = now;

  noInterrupts();
  uint32_t pulses = flowPulseCount;
  flowPulseCount = 0;
  interrupts();

  float flowHz = pulses / elapsedSec;
  float flowRate = flowHz / YFS201_FACTOR; // L/min
  totalLiters += (flowRate / 60.0f) * elapsedSec;

  float phVoltage  = readAveragedVoltage(PH_PIN);
  float tdsVoltage = readAveragedVoltage(TDS_PIN);
  float ph         = voltageToPh(phVoltage);
  float tds        = voltageToTds(tdsVoltage, WATER_TEMP_C);

  float dPh  = hasPrevSample ? (ph - prevPh) : 0.0f;
  float dTds = hasPrevSample ? (tds - prevTds) : 0.0f;
  prevPh = ph;
  prevTds = tds;
  hasPrevSample = true;

  // --- ON-DEVICE EDGE AI INFERENCE ---
  unsigned long tStartUs = micros();
  AquaguardEdgeResult edge = aquaguardEdgePredict(
    ph, phVoltage, tds, tdsVoltage, flowRate, dPh, dTds
  );
  unsigned long inferenceUs = micros() - tStartUs;

  bool greenLedOn = false;
  bool redLedOn = false;
  applyLocalEdgeIndicators(edge, greenLedOn, redLedOn);
  updateLcdDisplay(ph, tds, flowRate, edge);

  bool alertActive = (edge.predictedClass >= 2);
  int rssi = (WiFi.status() == WL_CONNECTED) ? WiFi.RSSI() : -100;

  Serial.printf(
    "[EdgeAI] class=%d (%s) conf=%.1f%% risk=%.1f/100 latency=%lu us | pH=%.2f (%.2fV) TDS=%.0f (%.2fV) Flow=%.2f\n",
    edge.predictedClass,
    edge.label,
    edge.confidence * 100.0f,
    edge.riskScore,
    inferenceUs,
    ph,
    phVoltage,
    tds,
    tdsVoltage,
    flowRate
  );

  if (WiFi.status() == WL_CONNECTED) {
    char jsonPayload[640];
    snprintf(
      jsonPayload,
      sizeof(jsonPayload),
      "{\"ph\":%.2f,\"phVoltage\":%.3f,\"tds\":%.0f,\"tdsVoltage\":%.3f,"
      "\"flowRate\":%.2f,\"totalLiters\":%.2f,\"alert\":%s,\"wifiRssi\":%d,"
      "\"firmwareVersion\":\"v2.0.0-EdgeAI-ESP32\","
      "\"edgeAi\":{\"predictedClass\":%d,\"label\":\"%s\",\"confidence\":%.4f,"
      "\"riskScore\":%.1f,\"inferenceUs\":%lu,\"offlineAutonomous\":false,"
      "\"greenLed\":%s,\"redLed\":%s,\"modelVersion\":\"%s\","
      "\"probabilities\":[%.4f,%.4f,%.4f,%.4f]}}",
      ph,
      phVoltage,
      tds,
      tdsVoltage,
      flowRate,
      totalLiters,
      alertActive ? "true" : "false",
      rssi,
      edge.predictedClass,
      edge.label,
      edge.confidence,
      edge.riskScore,
      inferenceUs,
      greenLedOn ? "true" : "false",
      redLedOn ? "true" : "false",
      AQUAGUARD_MODEL_VERSION,
      edge.probabilities[0],
      edge.probabilities[1],
      edge.probabilities[2],
      edge.probabilities[3]
    );
    sendFirebaseJson(DEVICE_PATH, "PUT", jsonPayload);

    // Store persistent historical log every 10s or immediately when Edge AI class changes
    if ((now - lastHistoryMs >= HISTORY_INTERVAL_MS) || (edge.predictedClass != lastHistoryClass)) {
      char histPayload[384];
      snprintf(
        histPayload,
        sizeof(histPayload),
        "{\"timestamp\":{\".sv\":\"timestamp\"},\"ph\":%.2f,\"phVoltage\":%.3f,"
        "\"tds\":%.0f,\"tdsVoltage\":%.3f,\"flowRate\":%.2f,\"totalLiters\":%.2f,"
        "\"wifiRssi\":%d,\"edgeClass\":\"%s\",\"edgeConfidence\":%.1f,\"edgeRisk\":%.1f}",
        ph,
        phVoltage,
        tds,
        tdsVoltage,
        flowRate,
        totalLiters,
        rssi,
        edge.label,
        edge.confidence * 100.0f,
        edge.riskScore
      );
      if (sendFirebaseJson(HISTORY_PATH, "POST", histPayload)) {
        lastHistoryMs = now;
        lastHistoryClass = edge.predictedClass;
      }
    }
  }
}

