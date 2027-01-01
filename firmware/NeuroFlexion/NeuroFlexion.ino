/*
 * NeuroFlexion glove controller: five solenoid valves on an ESP32.
 *
 * Board: an original ESP32 (WROOM / WROVER). The S2, S3 and C3 have no Bluetooth
 * Classic and will not appear as a serial port on a Mac.
 * Build: Tools > Partition Scheme > "Huge APP". Bluetooth and Wi-Fi together do
 * not fit the default layout.
 *
 * One letter per command, 115200 baud, over Bluetooth ("NeuroFlexion") or USB:
 *   F  close all fingers      T I M R P  close one finger      0  open
 *   H  heartbeat              B  forget paired computers (USB only)
 *
 * The valves open the hand on their own when
 *   - the Bluetooth client disconnects
 *   - nothing has been received for FAILSAFE_MS
 *   - a finger has been held closed for MAX_ON_MS. No heartbeat or repeated
 *     command extends this, and closing is blocked until a 0 arrives.
 */
#include "BluetoothSerial.h"
#include <WiFi.h>

BluetoothSerial SerialBT;

// GPIO → valve driver input
#define SOL_THUMB  26
#define SOL_INDEX  27
#define SOL_MIDDLE 25
#define SOL_RING   33
#define SOL_PINKY  32

// The laptop sends a heartbeat every 2 s; this only fires if the link has gone quiet.
#define FAILSAFE_MS 5000
// Longest time any valve stays on, whatever the laptop says.
#define MAX_ON_MS 20000

// Power-bank keep-alive: every KEEPALIVE_PERIOD_MS, raise the current draw for a moment.
// Default burst is a Wi-Fi scan (~100 mA extra for ~1-2 s, no extra hardware).
// If a dummy load (resistor through a logic-level MOSFET) is wired, set its pin here
// and it is pulsed for KEEPALIVE_PULSE_MS instead.
#define KEEPALIVE_PERIOD_MS 10000
#define KEEPALIVE_LOAD_PIN  -1
#define KEEPALIVE_PULSE_MS  300
// The Wi-Fi scan shares the radio with Bluetooth, so it waits while the glove is
// discoverable for pairing: for this long after boot, and after a client disconnects.
#define PAIRING_WINDOW_MS   120000

bool valvesOn = false;
bool locked = false;              // set by the MAX_ON_MS limit, cleared by 0
unsigned long valvesOnSinceMs = 0;
bool btClient = false;
unsigned long lastBtChangeMs = 0;
unsigned long lastRxMs = 0;
unsigned long lastKeepAliveMs = 0;

void releaseAll() {
  digitalWrite(SOL_THUMB, LOW);
  digitalWrite(SOL_INDEX, LOW);
  digitalWrite(SOL_MIDDLE, LOW);
  digitalWrite(SOL_RING, LOW);
  digitalWrite(SOL_PINKY, LOW);
  valvesOn = false;
}

void reply(const char *text) {
  Serial.println(text);
  SerialBT.println(text);
}

void closeFingers(const int *pins, int n, const char *ack) {
  if (locked) {
    reply("ERR:LOCKED");
    return;
  }
  if (!valvesOn) valvesOnSinceMs = millis();
  valvesOn = true;
  for (int i = 0; i < n; i++) digitalWrite(pins[i], HIGH);
  reply(ack);
}

void closeFingers(int pin, const char *ack) { closeFingers(&pin, 1, ack); }

void processCmd(char cmd, bool fromUsb) {
  if (cmd == '\r' || cmd == '\n' || cmd == '\t' || cmd == ' ') return;
  lastRxMs = millis();

  Serial.print("CMD: ");
  Serial.print(cmd);
  Serial.println(fromUsb ? " (usb)" : " (bt)");

  switch (cmd) {
    case 'F': {
      const int all[] = {SOL_THUMB, SOL_INDEX, SOL_MIDDLE, SOL_RING, SOL_PINKY};
      closeFingers(all, 5, "ACK:FIST");
      break;
    }
    case 'T': closeFingers(SOL_THUMB, "ACK:THUMB"); break;
    case 'I': closeFingers(SOL_INDEX, "ACK:INDEX"); break;
    case 'M': closeFingers(SOL_MIDDLE, "ACK:MIDDLE"); break;
    case 'R': closeFingers(SOL_RING, "ACK:RING"); break;
    case 'P': closeFingers(SOL_PINKY, "ACK:PINKY"); break;
    case '0':
      releaseAll();
      locked = false;
      reply("ACK:RELEASED");
      break;
    case 'H':
      reply("ACK:HEARTBEAT");
      break;
    case 'B':
      if (fromUsb) {
        SerialBT.deleteAllBondedDevices();
        Serial.println("ACK:BONDS_CLEARED");
        break;
      }
      // fall through: not accepted over Bluetooth
    default:
      reply("ERR:UNKNOWN_CMD");
      break;
  }
}

void onBtEvent(esp_spp_cb_event_t event, esp_spp_cb_param_t *param) {
  if (event == ESP_SPP_SRV_OPEN_EVT) {
    Serial.println("BT: client connected");
    btClient = true;
    lastRxMs = millis();
  } else if (event == ESP_SPP_CLOSE_EVT) {
    Serial.println("BT: client disconnected; releasing valves");
    btClient = false;
    lastBtChangeMs = millis();
    releaseAll();
  }
}

void keepAlive() {
  if (millis() - lastKeepAliveMs < KEEPALIVE_PERIOD_MS) return;
  lastKeepAliveMs = millis();
#if KEEPALIVE_LOAD_PIN >= 0
  digitalWrite(KEEPALIVE_LOAD_PIN, HIGH);
  delay(KEEPALIVE_PULSE_MS);
  digitalWrite(KEEPALIVE_LOAD_PIN, LOW);
#else
  // Skip while the hand is closed (radio free for commands) and while waiting to pair.
  bool pairingWindow = !btClient && millis() - lastBtChangeMs < PAIRING_WINDOW_MS;
  if (!valvesOn && !pairingWindow && WiFi.scanComplete() != WIFI_SCAN_RUNNING) {
    WiFi.scanDelete();
    WiFi.scanNetworks(true, false, true, 120);  // async, passive, ~120 ms per channel
  }
#endif
}

void setup() {
  Serial.begin(115200);
  delay(100);
  Serial.printf("NeuroFlexion chip: %s (USB Serial = commands + debug)\n", ESP.getChipModel());

  pinMode(SOL_THUMB, OUTPUT);
  pinMode(SOL_INDEX, OUTPUT);
  pinMode(SOL_MIDDLE, OUTPUT);
  pinMode(SOL_RING, OUTPUT);
  pinMode(SOL_PINKY, OUTPUT);
  releaseAll();
#if KEEPALIVE_LOAD_PIN >= 0
  pinMode(KEEPALIVE_LOAD_PIN, OUTPUT);
  digitalWrite(KEEPALIVE_LOAD_PIN, LOW);
#else
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
#endif

  SerialBT.register_callback(onBtEvent);
  // "Just Works" pairing: no PIN and no code to confirm. Without this the stack can ask
  // for numeric confirmation, which BluetoothSerial refuses, so macOS never connects.
  SerialBT.enableSSP(false, false);
  SerialBT.onConfirmRequest([](uint32_t) { SerialBT.confirmReply(true); });
  SerialBT.onAuthComplete([](boolean ok) { Serial.printf("BT: pairing %s\n", ok ? "succeeded" : "failed"); });
  SerialBT.begin("NeuroFlexion");  // slave SPP, visible as "NeuroFlexion" when pairing
  delay(200);
  Serial.printf("BT: stored pairings %d\n", SerialBT.getNumberOfBondedDevices());

  Serial.println("NeuroFlexion ready");
  SerialBT.println("READY");
}

void loop() {
  while (SerialBT.available()) {
    processCmd((char)SerialBT.read(), false);
  }
  while (Serial.available()) {
    processCmd((char)Serial.read(), true);
  }
  if (valvesOn && millis() - lastRxMs > FAILSAFE_MS) {
    Serial.println("FAILSAFE: link quiet; releasing valves");
    releaseAll();
    reply("ACK:RELEASED");
  }
  if (valvesOn && millis() - valvesOnSinceMs > MAX_ON_MS) {
    Serial.println("LIMIT: held too long; releasing valves");
    releaseAll();
    locked = true;
    reply("ACK:RELEASED");
  }
  keepAlive();
}
