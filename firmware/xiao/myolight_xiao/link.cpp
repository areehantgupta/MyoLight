// BLE central side: find the Pico lamp, connect, write the brightness byte.
// Bluefruit (Seeed nRF52 non-mbed core) runs the stack in its own FreeRTOS
// task, so none of this blocks loop() - connect/discover happen in callbacks.
//
// UUIDs must match firmware/pico/myolight.gatt. host_tests/check_uuids.py
// checks they do, run it if either file is touched.

#include <bluefruit.h>
#include "link.h"

// 6e4c1a00-3b9d-4f62-a8e1-5c0d7b2f9e41 / 6e4c1a01-... , bytes little endian for Bluefruit
static const uint8_t SVC_UUID[16] = {0x41, 0x9e, 0x2f, 0x7b, 0x0d, 0x5c, 0xe1, 0xa8,
                                     0x62, 0x4f, 0x9d, 0x3b, 0x00, 0x1a, 0x4c, 0x6e};
static const uint8_t BRI_UUID[16] = {0x41, 0x9e, 0x2f, 0x7b, 0x0d, 0x5c, 0xe1, 0xa8,
                                     0x62, 0x4f, 0x9d, 0x3b, 0x01, 0x1a, 0x4c, 0x6e};

static BLEClientService lampSvc(SVC_UUID);
static BLEClientCharacteristic briChr(BRI_UUID);

static volatile bool ready = false;      // connected AND characteristic found
static volatile bool just_up = false;
static volatile uint16_t conn = BLE_CONN_HANDLE_INVALID;
static volatile uint8_t last_reason = 0;
static uint32_t n_fail = 0;

static void scan_cb(ble_gap_evt_adv_report_t *report) {
  // scanner only reports adverts with our service uuid (filterUuid below)
  Bluefruit.Central.connect(report);
}

static void conn_cb(uint16_t h) {
  conn = h;
  if (!lampSvc.discover(h) || !briChr.discover()) {
    // right uuid but no characteristic - wrong firmware on the pico?
    n_fail++;
    Bluefruit.disconnect(h);
    return;
  }
  ready = true;
  just_up = true;
}

static void disc_cb(uint16_t h, uint8_t reason) {
  (void)h;
  ready = false;
  conn = BLE_CONN_HANDLE_INVALID;
  last_reason = reason;
  // Scanner.restartOnDisconnect(true) takes care of reconnecting
}

void link_begin() {
  Bluefruit.begin(0, 1);       // 0 peripheral links, 1 central
  Bluefruit.setName("MyoLight band");
  Bluefruit.setTxPower(0);

  lampSvc.begin();
  briChr.begin();

  Bluefruit.Central.setConnectCallback(conn_cb);
  Bluefruit.Central.setDisconnectCallback(disc_cb);

  Bluefruit.Scanner.setRxCallback(scan_cb);
  Bluefruit.Scanner.restartOnDisconnect(true);
  Bluefruit.Scanner.filterUuid(lampSvc.uuid);
  Bluefruit.Scanner.setInterval(160, 80);   // units of 0.625ms -> 100ms / 50ms
  Bluefruit.Scanner.useActiveScan(false);
  Bluefruit.Scanner.start(0);
}

bool link_ready() { return ready; }

bool link_came_up() {
  if (!just_up) return false;
  just_up = false;
  return true;
}

bool link_write(uint8_t v) {
  if (!ready) return false;
  // write without response: the lamp doesn't need to ack every step of a twist,
  // and the TxGate resends after a reconnect anyway
  return briChr.write8(v) > 0;
}

uint8_t link_last_reason() { return last_reason; }
uint32_t link_failures() { return n_fail; }
