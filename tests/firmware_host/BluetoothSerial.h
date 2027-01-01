#pragma once
#include "shim.h"
enum esp_spp_cb_event_t { ESP_SPP_SRV_OPEN_EVT, ESP_SPP_CLOSE_EVT };
struct esp_spp_cb_param_t {};
struct BluetoothSerial : Port {
  void (*event)(esp_spp_cb_event_t, esp_spp_cb_param_t *) = nullptr;
  void register_callback(void (*f)(esp_spp_cb_event_t, esp_spp_cb_param_t *)) { event = f; }
  void enableSSP(bool, bool) {}
  void onConfirmRequest(void (*)(uint32_t)) {}
  void onAuthComplete(void (*)(boolean)) {}
  void confirmReply(bool) {}
  void deleteAllBondedDevices() {}
  int getNumberOfBondedDevices() { return 1; }
  void begin(const char *) { if (event) event(ESP_SPP_SRV_OPEN_EVT, nullptr); }
};
