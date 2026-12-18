#pragma once
// builds one serial log line with a trailing *XX checksum (xor of every char
// before the '*', same idea as NMEA). the parser uses it to throw away lines
// that got mangled or cut in half when the usb buffer overflowed.
#include <stdio.h>
#include <stdarg.h>
#include <stdint.h>

struct LogLine {
  char buf[160];
  int n = 0;

  void start(char type) { n = 0; buf[n++] = type; buf[n] = 0; }
  void add(const char *fmt, ...) {
    if (n >= (int)sizeof(buf) - 8) return;  // leave room for *XX\r\n
    buf[n++] = ',';
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(buf + n, sizeof(buf) - 8 - n, fmt, ap);
    va_end(ap);
    if (k > 0) n += k;
    if (n > (int)sizeof(buf) - 8) n = sizeof(buf) - 8;
  }
  const char *finish() {
    uint8_t cs = 0;
    for (int i = 0; i < n; i++) cs ^= (uint8_t)buf[i];
    snprintf(buf + n, 8, "*%02X\r\n", cs);
    return buf;
  }
};
