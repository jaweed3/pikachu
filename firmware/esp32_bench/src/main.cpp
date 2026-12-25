#include <Arduino.h>
#include <esp_timer.h>
#include <esp_heap_caps.h>
#include <esp_task_wdt.h>
#include <algorithm>
#include <cstring>
#include <vector>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/tflite_bridge/micro_error_reporter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "sample_inputs.h"

static constexpr size_t kArenaSize = 1300 * 1024;  // TFLM requested 1,201,152 B
static uint8_t* tensor_arena = nullptr;

static const float kExpectedLogits[NUM_SAMPLES][3] = {
    {1.3287704f, -4.8405209f, 2.5151725f},
    {0.0949122f, -0.3796487f, -0.1898243f},
    {1.0440339f, -1.1864021f, -0.5694730f},
};

void setup() {
  Serial.begin(115200);
  unsigned long t0 = millis();
  while (!Serial && (millis() - t0) < 3000) delay(10);

  Serial.println("=== ESP32-S3 SmartEars QAT int8 benchmark ===");
  Serial.printf("Chip=%s flash=%u B PSRAM=%u B free_heap_before=%u B free_psram=%u B\n",
                ESP.getChipModel(), (unsigned)ESP.getFlashChipSize(),
                (unsigned)ESP.getPsramSize(), (unsigned)esp_get_free_heap_size(),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  Serial.printf("Model bytes=%d, arena=%u B, samples=%d x %d\n",
                g_model_len, (unsigned)kArenaSize, NUM_SAMPLES, INPUT_SIZE);
  void* raw = heap_caps_malloc(kArenaSize + 16, MALLOC_CAP_SPIRAM);
  if (raw == nullptr) {
    Serial.println("FAIL PSRAM arena allocation");
    return;
  }
  uintptr_t addr = ((uintptr_t)raw + 15) & ~((uintptr_t)15);
  tensor_arena = reinterpret_cast<uint8_t*>(addr);

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("FAIL schema version %d != %d\n", model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  tflite::MicroMutableOpResolver<8> resolver;
  auto add = [&](TfLiteStatus st, const char* name) {
    if (st != kTfLiteOk) Serial.printf("FAIL register %s\n", name);
  };
  add(resolver.AddConv2D(), "CONV_2D");
  add(resolver.AddDepthwiseConv2D(), "DEPTHWISE_CONV_2D");
  add(resolver.AddMaxPool2D(), "MAX_POOL_2D");
  add(resolver.AddMean(), "MEAN");
  add(resolver.AddFullyConnected(), "FULLY_CONNECTED");
  add(resolver.AddDequantize(), "DEQUANTIZE");

  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, kArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    Serial.println("FAIL AllocateTensors (increase kArenaSize)");
    return;
  }
  TfLiteTensor* in = interpreter.input(0);
  TfLiteTensor* out = interpreter.output(0);
  Serial.printf("AllocateTensors OK: arena_used=%u B, input=%d bytes type=%d, output=%d bytes type=%d\n",
                (unsigned)interpreter.arena_used_bytes(), (unsigned)in->bytes, (int)in->type,
                (unsigned)out->bytes, (int)out->type);

  esp_task_wdt_delete(nullptr);  // benchmark single long inference without WDT reset
  Serial.println("Starting inference loop");
  constexpr int kRuns = 1;
  std::vector<float> latencies;
  latencies.reserve(NUM_SAMPLES * kRuns);
  float max_logit_diff = 0.0f;
  int correct = 0;

  for (int s = 0; s < NUM_SAMPLES; ++s) {
    Serial.printf("sample %d: fill input...\n", s);
    std::memcpy(in->data.int8, g_samples[s], INPUT_SIZE * sizeof(int8_t));
    float last_logits[3] = {0, 0, 0};
    for (int r = 0; r < kRuns; ++r) {
      if (r == 0) std::memcpy(in->data.int8, g_samples[s], INPUT_SIZE * sizeof(int8_t));
      int64_t t_start = esp_timer_get_time();
      if (interpreter.Invoke() != kTfLiteOk) {
        Serial.printf("FAIL Invoke sample=%d run=%d\n", s, r);
        return;
      }
      latencies.push_back((float)(esp_timer_get_time() - t_start) / 1000.0f);
      for (int c = 0; c < 3; ++c) last_logits[c] = out->data.f[c];
    }
    int pred = 0;
    for (int c = 1; c < 3; ++c) if (last_logits[c] > last_logits[pred]) pred = c;
    if (pred == g_sample_labels[s]) ++correct;
    for (int c = 0; c < 3; ++c)
      max_logit_diff = std::max(max_logit_diff, std::fabs(last_logits[c] - kExpectedLogits[s][c]));
    Serial.printf("sample=%d label=%d pred=%d logits=[%.4f, %.4f, %.4f] expected=[%.4f, %.4f, %.4f]\n",
                  s, g_sample_labels[s], pred, last_logits[0], last_logits[1], last_logits[2],
                  kExpectedLogits[s][0], kExpectedLogits[s][1], kExpectedLogits[s][2]);
  }
  std::sort(latencies.begin(), latencies.end());
  float sum = 0.0f;
  for (float v : latencies) sum += v;
  Serial.printf("RESULT runs=%u mean_ms=%.3f p50_ms=%.3f p95_ms=%.3f max_ms=%.3f correct=%d/%d max_logit_diff=%.4f free_heap_after=%u B\n",
                (unsigned)latencies.size(), sum / latencies.size(),
                latencies[latencies.size() / 2], latencies[(size_t)(latencies.size() * 0.95)],
                latencies.back(), correct, NUM_SAMPLES, max_logit_diff,
                (unsigned)esp_get_free_heap_size());
}

void loop() { delay(1000); }
