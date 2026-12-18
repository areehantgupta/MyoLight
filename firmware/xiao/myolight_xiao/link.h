#pragma once
#include <stdint.h>

void link_begin();
bool link_ready();
bool link_came_up();   // true once after each successful connect
bool link_write(uint8_t v);
uint8_t link_last_reason();
uint32_t link_failures();
