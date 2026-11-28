import modelWeights from './modelWeights.json' with { type: 'json' };

export const EDGE_CLASS_META = [
  {
    id: 0,
    label: 'Safe / Potable',
    shortLabel: 'POTABLE',
    badgeClass: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30',
    barColor: '#10b981',
    recommendation: 'Water quality meets potable standards. Green LED ON, LCD displays SAFE.'
  },
  {
    id: 1,
    label: 'Caution / Marginal',
    shortLabel: 'MARGINAL',
    badgeClass: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
    barColor: '#f59e0b',
    recommendation: 'Borderline chemistry or drift detected. Green + Red LEDs ON; inspect filter stage.'
  },
  {
    id: 2,
    label: 'Contaminated / Non-Potable',
    shortLabel: 'CONTAMINATED',
    badgeClass: 'bg-red-500/15 text-red-400 border-red-500/30',
    barColor: '#ef4444',
    recommendation: 'Unsafe water detected. Red LED ON & LCD shows CONTAM — unplug/switch off pump.'
  },
  {
    id: 3,
    label: 'Sensor Fault',
    shortLabel: 'SENSOR FAULT',
    badgeClass: 'bg-fuchsia-500/15 text-fuchsia-400 border-fuchsia-500/30',
    barColor: '#d946ef',
    recommendation: 'ADC voltage/reading mismatch or open probe. Red LED ON; check GPIO 34/35 wiring.'
  }
];

export const EDGE_SCENARIOS = [
  {
    id: 'safe',
    name: 'Safe Tap Water',
    description: 'Balanced pH 7.2 and low TDS 112 ppm',
    sample: { ph: 7.2, phVoltage: 1.62, tds: 112, tdsVoltage: 0.28, flowRate: 4.5, dPh: 0.02, dTds: 2 }
  },
  {
    id: 'marginal',
    name: 'Filter Aging / Marginal',
    description: 'Slightly acidic pH 6.25 and elevated TDS 225 ppm',
    sample: { ph: 6.25, phVoltage: 1.77, tds: 225, tdsVoltage: 0.54, flowRate: 3.8, dPh: -0.25, dTds: 24 }
  },
  {
    id: 'contaminated',
    name: 'Acidic + High TDS Spill',
    description: 'Severe pH drop (4.9) & TDS surge (460 ppm)',
    sample: { ph: 4.9, phVoltage: 1.99, tds: 460, tdsVoltage: 1.08, flowRate: 5.1, dPh: -1.3, dTds: 140 }
  },
  {
    id: 'alkaline',
    name: 'Alkaline Chemical Breach',
    description: 'Caustic pH spike (10.1) & 390 ppm solids',
    sample: { ph: 10.1, phVoltage: 1.15, tds: 390, tdsVoltage: 0.92, flowRate: 4.0, dPh: 1.4, dTds: 110 }
  },
  {
    id: 'fault',
    name: 'Disconnected Probe Fault',
    description: '0.01V floating ADC despite 290 ppm reading',
    sample: { ph: 7.1, phVoltage: 0.01, tds: 290, tdsVoltage: 0.01, flowRate: 2.0, dPh: 2.2, dTds: 180 }
  }
];

export function estimatePhVoltage(ph) {
  return Number(Math.max(0, Math.min(3.3, 1.65 + (7.0 - ph) * 0.16)).toFixed(3));
}

export function estimateTdsVoltage(tds) {
  if (tds <= 0) return 0;
  return Number(Math.max(0, Math.min(3.3, (tds / 430) * 0.95 + 0.03 * Math.sqrt(tds / 100))).toFixed(3));
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function formatLcdLines(ph, tds, flowRate, predictedClass, confidence) {
  const line1 = `pH:${Number(ph).toFixed(2).padStart(4, ' ')} TDS:${Math.round(tds).toString().padStart(4, ' ')}`.slice(0, 16);
  const tagMap = ['SAFE  ', 'MARG  ', 'CONTAM', 'FAULT '];
  const tag = tagMap[predictedClass] || 'SAFE  ';
  const confPct = Math.round((Number(confidence) || 0) * 100).toString().padStart(3, ' ');
  const suffix = predictedClass === 3 ? 'CHK' : `${Number(flowRate).toFixed(1)}L`;
  const line2 = `${tag}${confPct}% ${suffix}`.slice(0, 16);
  return { lcdLine1: line1, lcdLine2: line2 };
}

/**
 * Runs exact MLP forward pass matching esp32_firmware/aquaguard_edge_model.h.
 */
export function runBrowserEdgeInference(input) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const raw = [
    Number(input.ph) || 0,
    Number(input.phVoltage) || 0,
    Number(input.tds) || 0,
    Number(input.tdsVoltage) || 0,
    Number(input.flowRate) || 0,
    Number(input.dPh) || 0,
    Number(input.dTds) || 0
  ];

  const { mean, std } = modelWeights.normalization;
  let activations = raw.map((val, idx) => (val - mean[idx]) / std[idx]);

  for (const layer of modelWeights.layers) {
    const next = new Array(layer.biases.length);
    for (let i = 0; i < layer.biases.length; i++) {
      let sum = layer.biases[i];
      const wRow = layer.weights[i];
      for (let j = 0; j < activations.length; j++) {
        sum += wRow[j] * activations[j];
      }
      next[i] = layer.activation === 'relu' ? (sum > 0 ? sum : 0) : sum;
    }
    activations = layer.activation === 'softmax' ? softmax(next) : next;
  }

  let predictedClass = 0;
  let confidence = 0;
  activations.forEach((p, idx) => {
    if (p > confidence) {
      confidence = p;
      predictedClass = idx;
    }
  });

  const riskScore = Math.min(
    100,
    Math.max(0, Number(((activations[1] * 45) + (activations[2] * 100) + (activations[3] * 85)).toFixed(1)))
  );
  const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  const meta = EDGE_CLASS_META[predictedClass] || EDGE_CLASS_META[0];
  const { lcdLine1, lcdLine2 } = formatLcdLines(raw[0], raw[2], raw[4], predictedClass, confidence);

  return {
    predictedClass,
    label: meta.label,
    confidence: Number(confidence.toFixed(4)),
    riskScore,
    probabilities: activations.map((p) => Number(p.toFixed(4))),
    inferenceUs: Math.max(25, Math.round(elapsedMs * 1000)),
    offlineAutonomous: false,
    greenLed: predictedClass === 0 || predictedClass === 1,
    redLed: predictedClass >= 1,
    lcdLine1,
    lcdLine2,
    modelVersion: modelWeights.modelVersion,
    source: 'browser-edge',
    recommendation: meta.recommendation,
    features: {
      ph: raw[0],
      phVoltage: raw[1],
      tds: raw[2],
      tdsVoltage: raw[3],
      flowRate: raw[4],
      dPh: Number(raw[5].toFixed(3)),
      dTds: Number(raw[6].toFixed(1))
    }
  };
}

/**
 * Prefers on-device ESP32 Edge AI results from RTDB when present,
 * falling back seamlessly to synchronized browser-side edge inference.
 */
export function resolveEdgeInference(rtdbEdgeAi, telemetry, prevTelemetry) {
  const dPh = prevTelemetry ? telemetry.ph - prevTelemetry.ph : 0;
  const dTds = prevTelemetry ? telemetry.tds - prevTelemetry.tds : 0;

  if (rtdbEdgeAi && typeof rtdbEdgeAi.predictedClass === 'number') {
    const cls = Math.max(0, Math.min(3, rtdbEdgeAi.predictedClass));
    const meta = EDGE_CLASS_META[cls] || EDGE_CLASS_META[0];
    const probs = Array.isArray(rtdbEdgeAi.probabilities) && rtdbEdgeAi.probabilities.length === 4
      ? rtdbEdgeAi.probabilities.map((p) => Number(p) || 0)
      : [0, 0, 0, 0];
    const confidence = Number(rtdbEdgeAi.confidence) || 0;
    const { lcdLine1, lcdLine2 } = formatLcdLines(telemetry.ph, telemetry.tds, telemetry.flowRate, cls, confidence);

    return {
      predictedClass: cls,
      label: rtdbEdgeAi.label || meta.label,
      confidence,
      riskScore: Number(rtdbEdgeAi.riskScore) || 0,
      probabilities: probs,
      inferenceUs: Number(rtdbEdgeAi.inferenceUs) || 120,
      offlineAutonomous: Boolean(rtdbEdgeAi.offlineAutonomous),
      greenLed: Boolean(rtdbEdgeAi.greenLed ?? (cls === 0 || cls === 1)),
      redLed: Boolean(rtdbEdgeAi.redLed ?? (cls >= 1)),
      lcdLine1,
      lcdLine2,
      modelVersion: rtdbEdgeAi.modelVersion || modelWeights.modelVersion,
      source: 'esp32-on-device',
      recommendation: meta.recommendation,
      features: {
        ph: telemetry.ph,
        phVoltage: telemetry.phVoltage,
        tds: telemetry.tds,
        tdsVoltage: telemetry.tdsVoltage,
        flowRate: telemetry.flowRate,
        dPh: Number(dPh.toFixed(3)),
        dTds: Number(dTds.toFixed(1))
      }
    };
  }

  return runBrowserEdgeInference({
    ph: telemetry.ph,
    phVoltage: telemetry.phVoltage,
    tds: telemetry.tds,
    tdsVoltage: telemetry.tdsVoltage,
    flowRate: telemetry.flowRate,
    dPh,
    dTds
  });
}

export { modelWeights };
