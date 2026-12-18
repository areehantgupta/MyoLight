// MyoLight lamp - Raspberry Pi Pico 2 W, pico-sdk + BTstack
// BLE peripheral with one writable byte (brightness), drives the led transistor
// with gamma corrected pwm.
//
// build: see README in this folder (needs PICO_BOARD=pico2_w)

#include <stdio.h>
#include "pico/stdlib.h"
#include "pico/cyw43_arch.h"
#include "hardware/pwm.h"
#include "btstack.h"
#include "myolight.h"   // generated from myolight.gatt
#include "gamma.h"

#define LED_PIN 15       // gpio driving the NPN base resistor. change to match the wiring
#define PWM_TOP 65535    // 150MHz / 65536 = ~2.3kHz, above visible flicker
#define GAMMA 2.2f

#define BRI_HANDLE ATT_CHARACTERISTIC_6E4C1A01_3B9D_4F62_A8E1_5C0D7B2F9E41_01_VALUE_HANDLE

static GammaLut lut;
static uint slice, chan;
static uint8_t level = 0;            // latest valid brightness
static uint32_t n_ok = 0, n_bad = 0;
static hci_con_handle_t con = HCI_CON_HANDLE_INVALID;
static btstack_packet_callback_registration_t hci_cb;

// flags, 128-bit service uuid (little endian), name
static const uint8_t adv[] = {
  0x02, BLUETOOTH_DATA_TYPE_FLAGS, 0x06,
  0x11, BLUETOOTH_DATA_TYPE_COMPLETE_LIST_OF_128_BIT_SERVICE_CLASS_UUIDS,
  0x41, 0x9e, 0x2f, 0x7b, 0x0d, 0x5c, 0xe1, 0xa8, 0x62, 0x4f, 0x9d, 0x3b, 0x00, 0x1a, 0x4c, 0x6e,
  0x09, BLUETOOTH_DATA_TYPE_COMPLETE_LOCAL_NAME, 'M', 'y', 'o', 'L', 'i', 'g', 'h', 't',
};
static_assert(sizeof(adv) <= 31, "advert too long");

static void apply(uint8_t b) {
  level = b;
  pwm_set_chan_level(slice, chan, lut[b]);
}

static void start_adv() {
  bd_addr_t null_addr = {0};
  // 100ms interval (160 * 0.625). slower saves nothing worth having on mains power
  gap_advertisements_set_params(160, 160, 0, 0, null_addr, 0x07, 0x00);
  gap_advertisements_set_data(sizeof(adv), (uint8_t *)adv);
  gap_advertisements_enable(1);
}

static void packet_handler(uint8_t type, uint16_t channel, uint8_t *packet, uint16_t size) {
  (void)channel; (void)size;
  if (type != HCI_EVENT_PACKET) return;
  switch (hci_event_packet_get_type(packet)) {
    case BTSTACK_EVENT_STATE:
      if (btstack_event_state_get_state(packet) == HCI_STATE_WORKING) {
        start_adv();
        printf("advertising\n");
      }
      break;
    case HCI_EVENT_LE_META:
      if (hci_event_le_meta_get_subevent_code(packet) == HCI_SUBEVENT_LE_CONNECTION_COMPLETE) {
        con = hci_subevent_le_connection_complete_get_connection_handle(packet);
        printf("connected\n");
      }
      break;
    case HCI_EVENT_DISCONNECTION_COMPLETE:
      con = HCI_CON_HANDLE_INVALID;
      // keep the light where it was. going dark every time the band drops out
      // (walking out of range, battery swap) would be more annoying than useful
      printf("disconnected (reason 0x%02x), level stays %u\n",
             hci_event_disconnection_complete_get_reason(packet), level);
      start_adv();
      break;
    default:
      break;
  }
}

static uint16_t att_read(hci_con_handle_t h, uint16_t att, uint16_t off, uint8_t *buf, uint16_t sz) {
  (void)h;
  if (att == BRI_HANDLE) return att_read_callback_handle_blob(&level, 1, off, buf, sz);
  return 0;
}

static int att_write(hci_con_handle_t h, uint16_t att, uint16_t mode, uint16_t off, uint8_t *buf, uint16_t sz) {
  (void)h; (void)mode;
  if (att != BRI_HANDLE) return 0;
  if (off != 0 || !brightness_valid(buf, sz)) {
    n_bad++;
    return ATT_ERROR_INVALID_ATTRIBUTE_VALUE_LENGTH;
  }
  apply(buf[0]);
  n_ok++;
  return 0;
}

int main() {
  stdio_init_all();

  lut.build(GAMMA, PWM_TOP);
  gpio_set_function(LED_PIN, GPIO_FUNC_PWM);
  slice = pwm_gpio_to_slice_num(LED_PIN);
  chan = pwm_gpio_to_channel(LED_PIN);
  pwm_config pc = pwm_get_default_config();
  pwm_config_set_wrap(&pc, PWM_TOP);
  pwm_config_set_clkdiv(&pc, 1.0f);
  pwm_init(slice, &pc, true);
  apply(0);

  if (cyw43_arch_init()) {
    printf("cyw43 init failed\n");
    return 1;
  }

  l2cap_init();
  sm_init();
  att_server_init(profile_data, att_read, att_write);
  hci_cb.callback = &packet_handler;
  hci_add_event_handler(&hci_cb);
  att_server_register_packet_handler(packet_handler);
  hci_power_control(HCI_POWER_ON);

  // everything else happens in btstack callbacks (background mode of
  // pico_cyw43_arch). main loop just reports now and then over usb
  uint32_t last = 0;
  while (true) {
    sleep_ms(100);
    uint32_t now = to_ms_since_boot(get_absolute_time());
    if (now - last >= 5000) {
      last = now;
      printf("level %u ok %lu bad %lu %s\n", level, (unsigned long)n_ok, (unsigned long)n_bad,
             con == HCI_CON_HANDLE_INVALID ? "no link" : "linked");
    }
  }
}
