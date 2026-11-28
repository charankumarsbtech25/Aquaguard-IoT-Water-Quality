/*
 * Aquaguard Edge AI Firmware - ESP32 DevKit V1
 *
 * Runs on-device TinyML water potability & contamination classification
 * using a quantized/float32 7->16->12->4 MLP in aquaguard_edge_model.h.
 *
 * Autonomous Edge Safety:
 *   Even if Wi-Fi or Firebase RTDB is unreachable, the ESP32 classifies
 *   water quality locally in < 200 microseconds and triggers the local
 *   solenoid shutoff relay + buzzer on Contamination / Sensor Fault.
 */

#include <WiFi.h>
#include <Firebase_ESP_Client.h>
#include <addons/TokenHelper.h>
#include <addons/RTDBHelper.h>

#include "aquaguard_edge_model.h"

// ---------------- USER CONFIGURATION ----------------
#define WIFI_SSID       "YOUR_WIFI_SSID"
#define WIFI_PASSWORD   "YOUR_WIFI_PASSWORD"
#define API_KEY         "YOUR_FIREBASE_WEB_API_KEY"
#define DATABASE_URL    "https://iot-project-95a7a-default-rtdb.firebaseio.com/"
#define DEVICE_PATH     "/devices/aquaguard"
// ----------------------------------------------------

// Hardware Pins (aligned with Aquaguard Dashboard Diagnostics)
constexpr int PH_PIN          = 34;  // Analog ADC1_CH6
constexpr int TDS_PIN         = 35;  // Analog ADC1_CH7
constexpr int FLOW_PIN        = 27;  // YF-S201 Hall-effect pulse interrupt
constexpr int RELAY_VALVE_PIN = 26;  // Active-HIGH solenoid shutoff relay
constexpr int BUZZER_PIN      = 25;  // Local piezoelectric alarm
constexpr int STATUS_LED_PIN  = 2;   // ESP32 built-in LED

// Calibration Constants (adjust for your probe buffer calibration)
constexpr float ADC_VREF       = 3.3f;
constexpr float ADC_MAX        = 4095.0f;
constexpr float PH_NEUTRAL_V   = 1.65f;  // Voltage at pH 7.0 on 3.3V divider
constexpr float PH_SLOPE       = -6.25f; // pH units per Volt delta
constexpr float WATER_TEMP_C   = 25.0f;
constexpr float YFS201_FACTOR  = 7.5f;   // Hz = 7.5 * FlowRate (L/min)

constexpr unsigned long SAMPLE_INTERVAL_MS = 2000;
constexpr unsigned long WIFI_RETRY_MS      = 15000;

FirebaseData fbdo;
FirebaseAuth auth;
FirebaseConfig config;

volatile uint32_t flowPulseCount = 0;
unsigned long lastSampleMs = 0;
unsigned long lastWifiAttemptMs = 0;
bool firebaseReady = false;

float totalLiters = 0.0f;
float prevPh = 7.0f;
float prevTds = 100.0f;
bool hasPrevSample = false;

void IRAM_ATTR onFlowPulse() {
  flowPulseCount++;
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
  return 7.0f + (voltage - PH_NEUTRAL_V) * PH_SLOPE;
}

float voltageToTds(float voltage, float tempC) {
  float compCoeff = 1.0f + 0.02f * (tempC - 25.0f);
  float compV = voltage / compCoeff;
  float tds = (133.42f * compV * compV * compV
             - 255.86f * compV * compV
             + 857.39f * compV) * 0.5f;
  return (tds < 0.0f) ? 0.0f : tds;
}

void initFirebase() {
  config.api_key = API_KEY;
  config.database_url = DATABASE_URL;
  if (Firebase.signUp(&config, &auth, "", "")) {
    firebaseReady = true;
  }
  config.token_status_callback = tokenStatusCallback;
  Firebase.begin(&config, &auth);
  Firebase.reconnectWiFi(true);
}

void applyLocalEdgeSafety(const AquaguardEdgeResult& edge) {
  // Class 2 = Contaminated / Non-Potable -> Shut valve + sound alarm
  // Class 3 = Sensor Fault               -> Sound intermittent warning
  bool shutoffValve = (edge.predictedClass == 2);
  bool soundAlarm   = (edge.predictedClass == 2 || edge.predictedClass == 3);

  digitalWrite(RELAY_VALVE_PIN, shutoffValve ? HIGH : LOW);
  digitalWrite(BUZZER_PIN, soundAlarm ? HIGH : LOW);
  digitalWrite(STATUS_LED_PIN, (edge.predictedClass == 0) ? HIGH : LOW);
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);

  pinMode(FLOW_PIN, INPUT_PULLUP);
  pinMode(RELAY_VALVE_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(STATUS_LED_PIN, OUTPUT);

  digitalWrite(RELAY_VALVE_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);

  attachInterrupt(digitalPinToInterrupt(FLOW_PIN), onFlowPulse, FALLING);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("[Aquaguard] Connecting to Wi-Fi");
  unsigned long startWait = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startWait < 8000) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("[Aquaguard] Connected IP: ");
    Serial.println(WiFi.localIP());
    initFirebase();
  } else {
    Serial.println("[Aquaguard] Wi-Fi offline; running in autonomous Edge AI mode.");
  }

  lastSampleMs = millis();
}

void loop() {
  unsigned long now = millis();

  // Background Wi-Fi reconnect without blocking Edge AI inference
  if (WiFi.status() != WL_CONNECTED && (now - lastWifiAttemptMs >= WIFI_RETRY_MS)) {
    lastWifiAttemptMs = now;
    WiFi.reconnect();
  } else if (WiFi.status() == WL_CONNECTED && !firebaseReady) {
    initFirebase();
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

  applyLocalEdgeSafety(edge);

  bool alertActive = (edge.predictedClass >= 2);
  int rssi = (WiFi.status() == WL_CONNECTED) ? WiFi.RSSI() : -100;

  Serial.printf(
    "[EdgeAI] class=%d (%s) conf=%.1f%% risk=%.1f/100 latency=%lu us | pH=%.2f TDS=%.0f Flow=%.2f\n",
    edge.predictedClass,
    edge.label,
    edge.confidence * 100.0f,
    edge.riskScore,
    inferenceUs,
    ph,
    tds,
    flowRate
  );

  if (WiFi.status() == WL_CONNECTED && Firebase.ready()) {
    FirebaseJson json;
    json.set("ph", roundf(ph * 100.0f) / 100.0f);
    json.set("phVoltage", roundf(phVoltage * 1000.0f) / 1000.0f);
    json.set("tds", roundf(tds));
    json.set("tdsVoltage", roundf(tdsVoltage * 1000.0f) / 1000.0f);
    json.set("flowRate", roundf(flowRate * 100.0f) / 100.0f);
    json.set("totalLiters", roundf(totalLiters * 100.0f) / 100.0f);
    json.set("alert", alertActive);
    json.set("wifiRssi", rssi);
    json.set("firmwareVersion", "v2.0.0-EdgeAI-ESP32");

    FirebaseJson edgeJson;
    edgeJson.set("predictedClass", edge.predictedClass);
    edgeJson.set("label", edge.label);
    edgeJson.set("confidence", roundf(edge.confidence * 10000.0f) / 10000.0f);
    edgeJson.set("riskScore", roundf(edge.riskScore * 10.0f) / 10.0f);
    edgeJson.set("inferenceUs", static_cast<int>(inferenceUs));
    edgeJson.set("offlineAutonomous", (WiFi.status() != WL_CONNECTED));
    edgeJson.set("valveShutoff", (edge.predictedClass == 2));
    edgeJson.set("modelVersion", AQUAGUARD_MODEL_VERSION);

    FirebaseJsonArray probsArr;
    for (int i = 0; i < AQUAGUARD_NUM_CLASSES; i++) {
      probsArr.add(roundf(edge.probabilities[i] * 10000.0f) / 10000.0f);
    }
    edgeJson.set("probabilities", probsArr);

    json.set("edgeAi", edgeJson);

    if (!Firebase.RTDB.setJSON(&fbdo, DEVICE_PATH, &json)) {
      Serial.print("[Firebase] Write error: ");
      Serial.println(fbdo.errorReason());
    }
  }
}

