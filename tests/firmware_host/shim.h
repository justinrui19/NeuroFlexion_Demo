// Just enough of the Arduino API to run NeuroFlexion.ino on a laptop. Bluetooth is a
// pseudo-terminal, USB serial is stdin/stdout, and pin changes are printed as "PIN n v".
#pragma once
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <thread>
#include <unistd.h>
#define HIGH 1
#define LOW 0
#define OUTPUT 1
#define WIFI_STA 1
#define WIFI_SCAN_RUNNING (-1)
typedef bool boolean;
// SPEEDUP lets a test reach the long safety timers quickly.
inline unsigned long millis() {
  static auto t0 = std::chrono::steady_clock::now();
  static double k = getenv("SPEEDUP") ? atof(getenv("SPEEDUP")) : 1;
  return (unsigned long)(k * std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}
inline void delay(unsigned long ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
inline void pinMode(int, int) {}
inline void digitalWrite(int pin, int v) {
  static int last[64] = {};
  if (last[pin] != v) { last[pin] = v; printf("PIN %d %d\n", pin, v); fflush(stdout); }
}
struct Port {
  int in = -1, out = -1;
  void begin(long) {}
  int available() { pollfd p{in, POLLIN, 0}; return in >= 0 && poll(&p, 1, 0) > 0 && (p.revents & POLLIN); }
  int read() { unsigned char c; return ::read(in, &c, 1) == 1 ? c : -1; }
  void print(const char *s) { (void)!::write(out, s, strlen(s)); }
  void print(char c) { (void)!::write(out, &c, 1); }
  void println(const char *s) { std::string t = std::string(s) + "\r\n"; (void)!::write(out, t.data(), t.size()); }
  void printf(const char *f, ...) { char b[256]; va_list a; va_start(a, f); vsnprintf(b, 256, f, a); va_end(a); print(b); }
};
inline Port Serial;
struct { const char *getChipModel() { return "host"; } } inline ESP;
struct { void mode(int) {} void disconnect() {} int scanComplete() { return 0; } void scanDelete() {} void scanNetworks(bool, bool, bool, int) {} } inline WiFi;
