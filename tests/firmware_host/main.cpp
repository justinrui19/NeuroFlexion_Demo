#include "shim.h"
#include "../../firmware/NeuroFlexion/NeuroFlexion.ino"
int main(int, char **argv) {
  Serial.in = 0; Serial.out = 1;
  SerialBT.in = SerialBT.out = atoi(argv[1]);
  setup();
  for (;;) { loop(); delay(1); }
}
