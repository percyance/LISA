/*
 * LISA bench: 50 Hz readings of J6 on a NUCLEO-H753ZI (STM32CubeIDE, HAL).
 *
 * TIM2's update event (50 Hz) triggers ADC1 on PA3 (ADC12_INP15, the A0 pin of the Arduino header); the end-of-conversion
 * interrupt stores the 16-bit code in a ring buffer; the main loop sends "index,code,sync" lines over USART3, the ST-LINK
 * virtual COM port. sync = 1 when the 33500B's Sync Out rose during that 20 ms (optional wire, see README.md).
 * Paste each block into the USER CODE section of Core/Src/main.c named in its header; nothing else in main.c changes.
 */

/* ---- USER CODE BEGIN Includes ---- */
#include <stdio.h>
/* ---- USER CODE END Includes ---- */

/* ---- USER CODE BEGIN PV ---- */
#define RING 64u                                  /* 1.28 s of readings: the main loop never falls that far behind */
static volatile uint32_t ring_code[RING];
static volatile uint32_t ring_index[RING];
static volatile uint8_t ring_sync[RING];
static volatile uint32_t n_written = 0;          /* written by the ADC interrupt only */
static uint32_t n_sent = 0;                      /* main loop only */
static volatile uint32_t n_samples = 0;
static volatile uint8_t sync_seen = 0;
/* ---- USER CODE END PV ---- */

/* ---- USER CODE BEGIN 0 ---- */
void HAL_ADC_ConvCpltCallback(ADC_HandleTypeDef *hadc)
{
  if (hadc->Instance != ADC1) return;
  uint32_t k = n_written % RING;
  ring_code[k] = HAL_ADC_GetValue(hadc);
  ring_index[k] = n_samples++;
  ring_sync[k] = sync_seen;
  sync_seen = 0;
  n_written++;
}

#ifdef SYNC_IN_Pin
void HAL_GPIO_EXTI_Callback(uint16_t GPIO_Pin)
{
  if (GPIO_Pin == SYNC_IN_Pin) sync_seen = 1;
}
#endif
/* ---- USER CODE END 0 ---- */

/* ---- USER CODE BEGIN 2 ---- (after the MX_..._Init() calls) */
  HAL_ADCEx_Calibration_Start(&hadc1, ADC_CALIB_OFFSET_LINEARITY, ADC_SINGLE_ENDED);
  HAL_ADC_Start_IT(&hadc1);                       /* waits for TIM2 TRGO */
  HAL_TIM_Base_Start(&htim2);
  {
    static const char hdr[] = "# lisa_h753_adc50: index,code,sync; 16-bit code of J6 at 50 Hz, V = code * VDDA / 65535\r\n";
    HAL_UART_Transmit(&huart3, (uint8_t *)hdr, sizeof(hdr) - 1, 100);
  }
/* ---- USER CODE END 2 ---- */

/* ---- USER CODE BEGIN 3 ---- (inside while (1)) */
    while (n_sent != n_written) {
      if (n_written - n_sent > RING) {              /* overrun: report it and skip ahead */
        static const char ov[] = "# overrun\r\n";
        HAL_UART_Transmit(&huart3, (uint8_t *)ov, sizeof(ov) - 1, 10);
        n_sent = n_written - RING;
      }
      uint32_t k = n_sent % RING;
      char line[40];
      int n = snprintf(line, sizeof line, "%lu,%lu,%u\r\n", (unsigned long)ring_index[k],
                       (unsigned long)ring_code[k], (unsigned)ring_sync[k]);
      HAL_UART_Transmit(&huart3, (uint8_t *)line, (uint16_t)n, 10);
      n_sent++;
    }
/* ---- USER CODE END 3 ---- */
