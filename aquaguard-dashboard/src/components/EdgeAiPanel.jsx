import React, { useState, useMemo } from 'react';
import {
  Brain,
  Cpu,
  ShieldAlert,
  ShieldCheck,
  Activity,
  Zap,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  Wrench,
  Play
} from 'lucide-react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip
} from 'recharts';
import {
  EDGE_CLASS_META,
  EDGE_SCENARIOS,
  runBrowserEdgeInference,
  modelWeights
} from '../edgeAi/edgeInference';

export default function EdgeAiPanel({ edgeResult, history, onInjectScenario }) {
  const [sandboxInput, setSandboxInput] = useState(EDGE_SCENARIOS[0].sample);
  const [selectedScenarioId, setSelectedScenarioId] = useState('safe');

  const sandboxResult = useMemo(
    () => runBrowserEdgeInference(sandboxInput),
    [sandboxInput]
  );

  const activeMeta = EDGE_CLASS_META[edgeResult.predictedClass] || EDGE_CLASS_META[0];
  const cm = modelWeights.metrics?.confusionMatrix || [];

  const handleSelectScenario = (scenario) => {
    setSelectedScenarioId(scenario.id);
    setSandboxInput({ ...scenario.sample });
  };

  const renderVerdictIcon = (cls) => {
    if (cls === 0) return <ShieldCheck className="w-6 h-6 text-emerald-400" />;
    if (cls === 1) return <AlertTriangle className="w-6 h-6 text-amber-400" />;
    if (cls === 2) return <ShieldAlert className="w-6 h-6 text-red-400" />;
    return <Wrench className="w-6 h-6 text-fuchsia-400" />;
  };

  return (
    <div className="p-6 space-y-6">
      {/* Live Edge AI Verdict Header */}
      <div className="bg-gradient-to-r from-[#0e1628] via-[#131f3b] to-[#0e1628] border border-slate-800 rounded-2xl p-6 shadow-xl">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="px-2.5 py-1 rounded-full text-[11px] font-mono bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 flex items-center gap-1.5">
                <Brain className="w-3.5 h-3.5" />
                {edgeResult.source === 'esp32-on-device' ? 'ESP32 ON-DEVICE TINYML' : 'BROWSER EDGE INFERENCE'}
              </span>
              <span className={`px-3 py-1 rounded-full text-xs font-bold border ${activeMeta.badgeClass}`}>
                {activeMeta.shortLabel}
              </span>
              <span className="text-[11px] font-mono text-slate-400">
                Model: {edgeResult.modelVersion}
              </span>
            </div>

            <div className="flex items-center gap-3 pt-1">
              {renderVerdictIcon(edgeResult.predictedClass)}
              <h3 className="text-2xl font-bold text-white">{edgeResult.label}</h3>
            </div>
            <p className="text-xs text-slate-300 max-w-2xl">{edgeResult.recommendation}</p>
          </div>

          <div className="grid grid-cols-3 gap-3 shrink-0">
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-3.5 text-center">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Confidence</p>
              <p className="text-xl font-black font-mono text-cyan-400 mt-1">
                {(edgeResult.confidence * 100).toFixed(1)}%
              </p>
            </div>
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-3.5 text-center">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Risk Score</p>
              <p className={`text-xl font-black font-mono mt-1 ${edgeResult.riskScore >= 65
                ? 'text-red-400'
                : edgeResult.riskScore >= 25
                  ? 'text-amber-400'
                  : 'text-emerald-400'
                }`}>
                {edgeResult.riskScore.toFixed(0)}<span className="text-xs text-slate-500">/100</span>
              </p>
            </div>
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-3.5 text-center">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">Latency</p>
              <p className="text-xl font-black font-mono text-purple-400 mt-1">
                {edgeResult.inferenceUs} <span className="text-xs text-slate-400">µs</span>
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Probabilities + Feature Vector */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Softmax Class Probabilities */}
        <div className="bg-[#0e1628]/80 border border-slate-800/80 rounded-2xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-cyan-400" />
                Softmax Class Probabilities
              </h4>
              <p className="text-xs text-slate-400">Multi-class potability & probe fault confidence</p>
            </div>
            <div className="flex items-center gap-2">
              <span className={`text-[11px] font-mono px-2.5 py-1 rounded-lg border flex items-center gap-1.5 ${edgeResult.greenLed
                  ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30'
                  : 'bg-slate-900 text-slate-500 border-slate-800'
                }`}>
                <span className={`w-2 h-2 rounded-full ${edgeResult.greenLed ? 'bg-emerald-400' : 'bg-slate-600'}`} />
                GREEN LED
              </span>
              <span className={`text-[11px] font-mono px-2.5 py-1 rounded-lg border flex items-center gap-1.5 ${edgeResult.redLed
                  ? 'bg-red-500/15 text-red-400 border-red-500/30'
                  : 'bg-slate-900 text-slate-500 border-slate-800'
                }`}>
                <span className={`w-2 h-2 rounded-full ${edgeResult.redLed ? 'bg-red-400' : 'bg-slate-600'}`} />
                RED LED
              </span>
            </div>
          </div>

          <div className="space-y-3 pt-1">
            {EDGE_CLASS_META.map((meta, idx) => {
              const prob = (edgeResult.probabilities[idx] || 0) * 100;
              const isWinner = edgeResult.predictedClass === idx;
              return (
                <div key={meta.id} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className={`font-medium ${isWinner ? 'text-white font-bold' : 'text-slate-400'}`}>
                      {meta.label}
                    </span>
                    <span className="font-mono text-slate-200">{prob.toFixed(2)}%</span>
                  </div>
                  <div className="w-full h-2.5 bg-slate-900 rounded-full overflow-hidden border border-slate-800">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${Math.max(1.5, prob)}%`,
                        backgroundColor: meta.barColor
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* 16x2 I2C LCD Preview */}
          <div className="pt-2 border-t border-slate-800/80 flex items-center justify-between gap-4">
            <span className="text-[11px] text-slate-400 font-mono">16x2 I2C LCD (0x27)</span>
            <div className="bg-emerald-950/70 border border-emerald-500/40 rounded-lg px-3 py-1.5 font-mono text-[11px] leading-tight text-emerald-300 tracking-wider">
              <div>{edgeResult.lcdLine1}</div>
              <div>{edgeResult.lcdLine2}</div>
            </div>
          </div>
        </div>

        {/* Live 7-Feature Tensor */}
        <div className="bg-[#0e1628]/80 border border-slate-800/80 rounded-2xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <Cpu className="w-4 h-4 text-purple-400" />
                Live Edge Feature Vector (7 Inputs)
              </h4>
              <p className="text-xs text-slate-400">Sensor voltages & temporal deltas fed to MLP</p>
            </div>
            <span className="text-[11px] font-mono text-slate-400">7 → 16 → 12 → 4</span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs font-mono">
            {[
              { label: 'pH Level', value: edgeResult.features.ph.toFixed(2), unit: 'pH', color: 'text-purple-400' },
              { label: 'pH ADC (GPIO 34)', value: edgeResult.features.phVoltage.toFixed(3), unit: 'V', color: 'text-purple-300' },
              { label: 'TDS Solids', value: Math.round(edgeResult.features.tds), unit: 'ppm', color: 'text-cyan-400' },
              { label: 'TDS ADC (GPIO 35)', value: edgeResult.features.tdsVoltage.toFixed(3), unit: 'V', color: 'text-cyan-300' },
              { label: 'Flow Rate', value: edgeResult.features.flowRate.toFixed(2), unit: 'L/m', color: 'text-blue-400' },
              { label: 'Delta ΔpH / ΔTDS', value: `${edgeResult.features.dPh >= 0 ? '+' : ''}${edgeResult.features.dPh.toFixed(2)}`, unit: `/${edgeResult.features.dTds >= 0 ? '+' : ''}${edgeResult.features.dTds}`, color: 'text-amber-400' }
            ].map((item) => (
              <div key={item.label} className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
                <span className="text-[10px] text-slate-400 block">{item.label}</span>
                <span className={`text-base font-bold ${item.color} mt-0.5 block`}>
                  {item.value} <span className="text-[10px] text-slate-500">{item.unit}</span>
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Edge Risk Timeline & Interactive Scenario Sandbox */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Risk Score History */}
        <div className="bg-[#0e1628]/80 border border-slate-800/80 rounded-2xl p-5 shadow-lg">
          <div className="mb-4">
            <h4 className="text-sm font-bold text-white flex items-center gap-2">
              <Activity className="w-4 h-4 text-red-400" />
              Real-Time Edge AI Risk Score Timeline
            </h4>
            <p className="text-xs text-slate-400">Composite contamination & fault risk (0–100) over recent samples</p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={history.slice(-25)}>
                <defs>
                  <linearGradient id="colorEdgeRisk" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f43f5e" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#f43f5e" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="timeStr" stroke="#64748b" fontSize={10} />
                <YAxis stroke="#f43f5e" fontSize={10} domain={[0, 100]} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }} />
                <Area type="monotone" dataKey="edgeRisk" stroke="#f43f5e" fill="url(#colorEdgeRisk)" name="Risk Score (0-100)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Interactive Edge AI Scenario Sandbox */}
        <div className="bg-[#0e1628]/80 border border-slate-800/80 rounded-2xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h4 className="text-sm font-bold text-white flex items-center gap-2">
                <Zap className="w-4 h-4 text-amber-400" />
                Interactive Edge AI Scenario Tester
              </h4>
              <p className="text-xs text-slate-400">Test the exact TinyML weights on synthetic water or probe fault scenarios</p>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            {EDGE_SCENARIOS.map((sc) => (
              <button
                key={sc.id}
                onClick={() => handleSelectScenario(sc)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-all ${selectedScenarioId === sc.id
                  ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40'
                  : 'bg-slate-900 text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
              >
                {sc.name}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
            {[
              { key: 'ph', label: 'pH', step: '0.1' },
              { key: 'phVoltage', label: 'pH Volts', step: '0.05' },
              { key: 'tds', label: 'TDS (ppm)', step: '5' },
              { key: 'tdsVoltage', label: 'TDS Volts', step: '0.02' },
              { key: 'flowRate', label: 'Flow (L/m)', step: '0.5' },
              { key: 'dPh', label: 'ΔpH', step: '0.1' },
              { key: 'dTds', label: 'ΔTDS', step: '5' }
            ].map((field) => (
              <label key={field.key} className="bg-slate-900/80 border border-slate-800 rounded-lg p-2 block">
                <span className="text-[10px] text-slate-400 block">{field.label}</span>
                <input
                  type="number"
                  step={field.step}
                  value={sandboxInput[field.key]}
                  onChange={(e) => setSandboxInput({ ...sandboxInput, [field.key]: parseFloat(e.target.value) || 0 })}
                  className="w-full bg-transparent text-white font-mono text-xs mt-0.5 focus:outline-none"
                />
              </label>
            ))}
          </div>

          <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="flex items-center gap-2">
                <span className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${EDGE_CLASS_META[sandboxResult.predictedClass].badgeClass}`}>
                  {sandboxResult.label}
                </span>
                <span className="text-xs font-mono text-slate-300">
                  {(sandboxResult.confidence * 100).toFixed(1)}% conf &bull; Risk {sandboxResult.riskScore}/100
                </span>
              </div>
              <p className="text-[11px] text-slate-400">{sandboxResult.recommendation}</p>
            </div>

            {onInjectScenario && (
              <button
                onClick={() => onInjectScenario(sandboxInput)}
                className="px-3.5 py-2 bg-gradient-to-r from-cyan-600 to-emerald-600 hover:from-cyan-500 hover:to-emerald-500 text-white rounded-xl text-xs font-semibold flex items-center gap-1.5 shrink-0"
              >
                <Play className="w-3.5 h-3.5" />
                Inject to Live Stream
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Model Validation Metrics & Confusion Matrix */}
      <div className="bg-[#0e1628]/80 border border-slate-800/80 rounded-2xl p-5 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h4 className="text-sm font-bold text-white flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 text-emerald-400" />
              Synchronized Model Validation Metrics ({modelWeights.modelVersion})
            </h4>
            <p className="text-xs text-slate-400">
              Identical float32 weights exported to <code className="text-cyan-400">esp32_firmware/aquaguard_edge_model.h</code> and <code className="text-cyan-400">src/edgeAi/modelWeights.json</code>
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs font-mono">
            <span className="text-slate-300">
              Train Acc: <strong className="text-emerald-400">{((modelWeights.metrics?.trainAccuracy || 0) * 100).toFixed(2)}%</strong>
            </span>
            <span className="text-slate-300">
              Validation Acc: <strong className="text-cyan-400">{((modelWeights.metrics?.testAccuracy || 0) * 100).toFixed(2)}%</strong>
            </span>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono border border-slate-800 rounded-xl overflow-hidden">
            <thead className="bg-slate-900 text-slate-400 text-[10px]">
              <tr>
                <th className="p-3">Actual \ Predicted</th>
                {EDGE_CLASS_META.map((m) => (
                  <th key={m.id} className="p-3">{m.shortLabel}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {cm.map((row, rIdx) => (
                <tr key={rIdx} className="bg-slate-950/40">
                  <td className="p-3 text-slate-300 font-semibold">{EDGE_CLASS_META[rIdx]?.label}</td>
                  {row.map((val, cIdx) => (
                    <td
                      key={cIdx}
                      className={`p-3 ${rIdx === cIdx ? 'text-emerald-400 font-bold bg-emerald-500/5' : val > 0 ? 'text-amber-400' : 'text-slate-600'}`}
                    >
                      {val}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

