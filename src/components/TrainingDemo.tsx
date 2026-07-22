import { useEffect, useMemo, useState, type CSSProperties } from 'react'
import katex from 'katex'
import {
  BrainCircuit,
  ChevronLeft,
  ChevronRight,
  Database,
  Gauge,
  Pause,
  Play,
  RotateCcw,
  TestTube2,
} from 'lucide-react'
import {
  MODEL_SPECS,
  createTrainingRun,
  createTwoMoonsDataset,
  predict,
  type DataPoint,
  type ModelSpec,
  type NetworkState,
  type TrainingRun,
  type TrainingSnapshot,
} from '../training/simulator'

const EPOCHS = 80
const PHASES = ['前向传播', '计算损失', '反向传播', '更新参数', '验证效果'] as const
type TrainingPhase = typeof PHASES[number] | '准备数据' | '测试模型'

function MathFormula({ children, display = false }: { children: string; display?: boolean }) {
  const html = useMemo(
    () => katex.renderToString(children, { throwOnError: false, displayMode: display, strict: false }),
    [children, display],
  )
  return <span className={display ? 'math math--display' : 'math'} dangerouslySetInnerHTML={{ __html: html }} />
}

function formatPercent(value: number) {
  return `${Math.round(value * 100)}%`
}

function modelShape(spec: ModelSpec) {
  return spec.layers.join(' → ')
}

function stepDetails(step: number) {
  if (step === 0) return { epoch: 0, phase: '准备数据' as TrainingPhase, phaseIndex: -1 }
  const trainingSteps = EPOCHS * PHASES.length
  if (step > trainingSteps) return { epoch: EPOCHS, phase: '测试模型' as TrainingPhase, phaseIndex: PHASES.length }
  const epoch = Math.ceil(step / PHASES.length)
  const phaseIndex = (step - 1) % PHASES.length
  return { epoch, phase: PHASES[phaseIndex], phaseIndex }
}

function visibleEpochForStep(step: number) {
  const details = stepDetails(step)
  if (details.phase === '测试模型') return EPOCHS
  if (details.epoch === 0) return 0
  return details.phaseIndex >= 3 ? details.epoch : details.epoch - 1
}

function phaseCopy(phase: TrainingPhase, epoch: number, spec: ModelSpec) {
  if (phase === '准备数据') return {
    title: '准备双月形数据集',
    summary: '训练集用于更新参数，验证集用于选择最佳轮次，测试集只在训练结束后使用。',
    formula: '\\mathcal{D}=\\mathcal{D}_{train}\\cup\\mathcal{D}_{val}\\cup\\mathcal{D}_{test}',
    note: '先隔离测试集，避免模型在训练过程中“偷看答案”。',
  }
  if (phase === '前向传播') return {
    title: `第 ${epoch} 轮 · 前向传播`,
    summary: `训练样本依次穿过 ${modelShape(spec)} 网络，得到当前预测概率。`,
    formula: 'Z^{[l]}=W^{[l]}A^{[l-1]}+b^{[l]},\\qquad A^{[l]}=g(Z^{[l]})',
    note: '决策边界由当前参数决定，此时还没有修改任何权重。',
  }
  if (phase === '计算损失') return {
    title: `第 ${epoch} 轮 · 计算损失`,
    summary: '比较预测与真实类别，将所有训练样本的错误汇总为一个标量。',
    formula: '\\mathcal{L}=-\\frac{1}{m}\\sum_{i=1}^{m}\\left[y_i\\log \\hat y_i+(1-y_i)\\log(1-\\hat y_i)\\right]',
    note: '损失越小，表示模型给真实类别分配的概率越高。',
  }
  if (phase === '反向传播') return {
    title: `第 ${epoch} 轮 · 反向传播`,
    summary: '从输出误差开始，按链式法则逐层计算每个参数对损失的影响。',
    formula: 'dZ^{[L]}=A^{[L]}-Y,\\qquad dW^{[l]}=\\frac{1}{m}dZ^{[l]}(A^{[l-1]})^T',
    note: '梯度只回答“参数应该往哪个方向移动”，参数尚未改变。',
  }
  if (phase === '更新参数') return {
    title: `第 ${epoch} 轮 · 更新参数`,
    summary: '用学习率缩放梯度，所有层的权重和偏置向更低损失方向移动。',
    formula: 'W^{[l]}\\leftarrow W^{[l]}-\\alpha dW^{[l]},\\qquad b^{[l]}\\leftarrow b^{[l]}-\\alpha db^{[l]}',
    note: '更新完成后，决策边界会立刻变化。',
  }
  if (phase === '验证效果') return {
    title: `第 ${epoch} 轮 · 验证效果`,
    summary: '在不参与梯度更新的验证集上检查泛化表现，并记录当前最佳轮次。',
    formula: 'l^*=\\arg\\min_l\\mathcal{L}_{val}^{(l)}',
    note: '最佳网络由验证损失选择，而不是由测试集成绩选择。',
  }
  return {
    title: '训练结束 · 使用测试集',
    summary: '载入验证集选出的最佳参数，只进行一次最终测试。',
    formula: '\\operatorname{Accuracy}_{test}=\\frac{\\text{预测正确的测试样本数}}{\\text{测试样本总数}}',
    note: '测试成绩用于估计模型面对未见数据时的表现。',
  }
}

function DecisionPlot({
  state,
  points,
  compact = false,
  showTest = false,
}: {
  state: NetworkState
  points: DataPoint[]
  compact?: boolean
  showTest?: boolean
}) {
  const width = compact ? 220 : 520
  const height = compact ? 142 : 330
  const columns = compact ? 18 : 32
  const rows = compact ? 12 : 22
  const domain = { minX: -1.35, maxX: 2.35, minY: -1.2, maxY: 1.35 }
  const cellWidth = width / columns
  const cellHeight = height / rows
  const visiblePoints = points.filter((point) => showTest ? point.split === 'test' : point.split !== 'test')
  const mapX = (x: number) => ((x - domain.minX) / (domain.maxX - domain.minX)) * width
  const mapY = (y: number) => height - ((y - domain.minY) / (domain.maxY - domain.minY)) * height

  return (
    <svg className={`decision-plot ${compact ? 'decision-plot--compact' : ''}`} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={showTest ? '测试集分类决策边界' : '训练过程中的分类决策边界'}>
      <rect width={width} height={height} className="decision-plot-bg" />
      {Array.from({ length: rows }, (_, row) => Array.from({ length: columns }, (_, column) => {
        const x = domain.minX + ((column + 0.5) / columns) * (domain.maxX - domain.minX)
        const y = domain.maxY - ((row + 0.5) / rows) * (domain.maxY - domain.minY)
        const probability = predict(state, x, y)
        return (
          <rect
            key={`${row}-${column}`}
            x={column * cellWidth}
            y={row * cellHeight}
            width={cellWidth + 0.5}
            height={cellHeight + 0.5}
            className={probability >= 0.5 ? 'decision-cell decision-cell--one' : 'decision-cell decision-cell--zero'}
            opacity={0.12 + Math.abs(probability - 0.5) * 0.32}
          />
        )
      }))}
      <line x1={0} y1={mapY(0)} x2={width} y2={mapY(0)} className="decision-axis" />
      <line x1={mapX(0)} y1={0} x2={mapX(0)} y2={height} className="decision-axis" />
      {visiblePoints.map((point, index) => (
        <circle
          key={`${point.split}-${point.label}-${index}`}
          cx={mapX(point.x)}
          cy={mapY(point.y)}
          r={compact ? 2.5 : 4}
          className={`data-point data-point--${point.label} ${point.split === 'validation' ? 'data-point--validation' : ''}`}
        />
      ))}
    </svg>
  )
}

function MiniNetwork({ spec, phase }: { spec: ModelSpec; phase: TrainingPhase }) {
  const width = 320
  const height = 150
  const gap = width / (spec.layers.length + 1)
  const positions = spec.layers.map((count, layerIndex) => {
    const span = Math.min(104, Math.max(0, (count - 1) * 24))
    const start = height / 2 - span / 2
    return Array.from({ length: count }, (_, neuronIndex) => ({
      x: gap * (layerIndex + 1),
      y: count === 1 ? height / 2 : start + neuronIndex * (span / (count - 1)),
    }))
  })
  const flow = phase === '反向传播' ? 'mini-edge--backward' : phase === '前向传播' ? 'mini-edge--forward' : phase === '更新参数' ? 'mini-edge--update' : ''
  return (
    <svg className="training-network" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${spec.name}，结构 ${modelShape(spec)}`}>
      {positions.slice(0, -1).map((column, layerIndex) => column.flatMap((from, fromIndex) => (
        positions[layerIndex + 1].map((to, toIndex) => (
          <line key={`${layerIndex}-${fromIndex}-${toIndex}`} x1={from.x + 9} y1={from.y} x2={to.x - 9} y2={to.y} className={`mini-edge ${flow}`} />
        ))
      )))}
      {positions.map((column, layerIndex) => column.map((point, neuronIndex) => (
        <g key={`${layerIndex}-${neuronIndex}`}>
          <circle cx={point.x} cy={point.y} r="9" className={`mini-node ${layerIndex === 0 ? 'mini-node--input' : layerIndex === positions.length - 1 ? 'mini-node--output' : ''}`} />
          <text x={point.x} y={point.y + 3} textAnchor="middle" className="mini-node-label">
            <tspan>{layerIndex === 0 ? 'x' : 'a'}</tspan>
            {layerIndex > 0 && <tspan className="mini-index" baselineShift="super">[{layerIndex}]</tspan>}
            <tspan className="mini-index" baselineShift="sub">{neuronIndex + 1}</tspan>
          </text>
        </g>
      )))}
      {positions.map((column, index) => <text key={`layer-${index}`} x={column[0].x} y="14" textAnchor="middle" className="mini-layer-label">{index === 0 ? '输入' : index === positions.length - 1 ? '输出' : `隐藏 ${index}`}</text>)}
    </svg>
  )
}

function LossSparkline({ snapshots, epoch }: { snapshots: TrainingSnapshot[]; epoch: number }) {
  const width = 280
  const height = 72
  const visible = snapshots.slice(0, Math.max(2, epoch + 1))
  const maxLoss = Math.max(...snapshots.map((snapshot) => snapshot.trainLoss), 0.7)
  const path = visible.map((snapshot, index) => {
    const x = (index / Math.max(1, snapshots.length - 1)) * width
    const y = height - (snapshot.trainLoss / maxLoss) * (height - 8) - 4
    return `${index === 0 ? 'M' : 'L'}${x.toFixed(2)},${y.toFixed(2)}`
  }).join(' ')
  return (
    <svg className="loss-sparkline" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="训练损失曲线">
      <line x1="0" y1={height - 4} x2={width} y2={height - 4} />
      <path d={path} />
    </svg>
  )
}

function ComparisonStrip({ runs, epoch, selected, onSelect, showTest }: {
  runs: TrainingRun[]
  epoch: number
  selected: ModelSpec['id']
  onSelect: (id: ModelSpec['id']) => void
  showTest: boolean
}) {
  const dataset = useMemo(() => createTwoMoonsDataset(), [])
  return (
    <section className="model-comparison" aria-label="模型效果对比">
      <div className="comparison-heading">
        <div><strong>同一数据集，比较表达能力</strong><span>点击模型查看完整训练细节</span></div>
        <small>更深不等于必然更好；结果也受数据量、正则化与训练方式影响。</small>
      </div>
      <div className="comparison-plots">
        {runs.map((run) => {
          const snapshot = showTest ? run.bestSnapshot : run.snapshots[Math.min(epoch, run.snapshots.length - 1)]
          return (
            <button key={run.spec.id} type="button" className={selected === run.spec.id ? 'selected' : ''} onClick={() => onSelect(run.spec.id)} aria-pressed={selected === run.spec.id}>
              <div className="comparison-plot-head"><strong>{run.spec.shortName}</strong><span>{modelShape(run.spec)}</span></div>
              <DecisionPlot state={snapshot.state} points={dataset} compact showTest={showTest} />
              <div className="comparison-metrics"><span>{showTest ? '测试' : '训练'}准确率</span><strong>{formatPercent(showTest ? run.bestSnapshot.testAccuracy : snapshot.trainAccuracy)}</strong><small>loss {(showTest ? run.bestSnapshot.testLoss : snapshot.trainLoss).toFixed(3)}</small></div>
            </button>
          )
        })}
      </div>
    </section>
  )
}

export default function TrainingDemo() {
  const dataset = useMemo(() => createTwoMoonsDataset(), [])
  const runs = useMemo(() => MODEL_SPECS.map((spec) => createTrainingRun(spec, dataset, EPOCHS)), [dataset])
  const [selectedModel, setSelectedModel] = useState<ModelSpec['id']>('deep')
  const [step, setStep] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const totalSteps = EPOCHS * PHASES.length + 1
  const details = stepDetails(step)
  const visibleEpoch = visibleEpochForStep(step)
  const selectedRun = runs.find((run) => run.spec.id === selectedModel) ?? runs[2]
  const selectedSnapshot = details.phase === '测试模型'
    ? selectedRun.bestSnapshot
    : selectedRun.snapshots[Math.min(visibleEpoch, EPOCHS)]
  const copy = phaseCopy(details.phase, details.epoch, selectedRun.spec)
  const showTest = details.phase === '测试模型'

  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => {
      setStep((current) => {
        if (current >= totalSteps) {
          setPlaying(false)
          return current
        }
        return current + 1
      })
    }, 720 / speed)
    return () => window.clearInterval(timer)
  }, [playing, speed, totalSteps])

  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement || event.target instanceof HTMLButtonElement) return
      if (event.key === 'ArrowRight') { setStep((current) => Math.min(totalSteps, current + 1)); setPlaying(false) }
      if (event.key === 'ArrowLeft') { setStep((current) => Math.max(0, current - 1)); setPlaying(false) }
      if (event.key === ' ') { event.preventDefault(); setPlaying((current) => !current) }
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  }, [totalSteps])

  const progress = (step / totalSteps) * 100
  const trainCount = dataset.filter((point) => point.split === 'train').length
  const validationCount = dataset.filter((point) => point.split === 'validation').length
  const testCount = dataset.filter((point) => point.split === 'test').length

  return (
    <main className="app-shell training-shell">
      <aside className="settings-panel training-settings" aria-label="训练演示设置">
        <div className="panel-heading"><Database size={17} /><div><h2>训练演示</h2><p>同一数据集同步训练三种网络</p></div></div>
        <section className="control-section training-dataset-summary">
          <div className="control-label"><span>模拟数据集</span><small>二维二分类</small></div>
          <strong>双月形 Two Moons</strong>
          <p>线性边界无法完整分开的非线性数据，用来观察隐藏层的作用。</p>
          <dl><div><dt>训练集</dt><dd>{trainCount}</dd></div><div><dt>验证集</dt><dd>{validationCount}</dd></div><div><dt>测试集</dt><dd>{testCount}</dd></div></dl>
        </section>
        <section className="control-section">
          <div className="control-label"><span>聚焦模型</span><small>三者同步训练</small></div>
          <div className="training-model-picker">
            {runs.map((run) => (
              <button key={run.spec.id} type="button" className={selectedModel === run.spec.id ? 'selected' : ''} onClick={() => setSelectedModel(run.spec.id)} aria-pressed={selectedModel === run.spec.id}>
                <span><strong>{run.spec.name}</strong><small>{modelShape(run.spec)}</small></span><ChevronRight size={14} />
              </button>
            ))}
          </div>
        </section>
        <section className="control-section training-controls">
          <div className="control-label"><span>训练控制</span><small>{EPOCHS} 个 Epoch</small></div>
          <label>播放速度
            <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
              <option value={0.5}>0.5× 慢速</option><option value={1}>1× 标准</option><option value={2}>2× 快速</option>
            </select>
          </label>
          <button type="button" onClick={() => { setStep(0); setPlaying(false) }}><RotateCcw size={14} /> 重新开始训练</button>
        </section>
        <p className="training-method-note">教学说明：每个 Epoch 使用完整训练集做一次梯度下降。最佳参数按验证损失选择，测试集不会参与训练。</p>
      </aside>

      <section className="workspace training-workspace" aria-label="神经网络训练动画">
        <div className="workspace-head training-workspace-head">
          <div><span className="workspace-kicker"><BrainCircuit size={14} /> {details.phase}</span><h2>{copy.title}</h2><p className="workspace-summary">{copy.summary}</p></div>
          <div className="training-readouts"><div><span>Epoch</span><strong>{details.epoch} / {EPOCHS}</strong></div><div><span>训练损失</span><strong>{selectedSnapshot.trainLoss.toFixed(3)}</strong></div><div><span>验证准确率</span><strong>{formatPercent(selectedSnapshot.validationAccuracy)}</strong></div></div>
        </div>
        <div className="training-stage">
          <div className="training-decision-panel">
            <div className="training-panel-title"><div><strong>{showTest ? '最终测试结果' : '决策边界如何变化'}</strong><span>{showTest ? `使用第 ${selectedRun.bestEpoch} 轮的最佳参数` : `${selectedRun.spec.name} · ${modelShape(selectedRun.spec)}`}</span></div><span className={`phase-chip phase-chip--${details.phase}`}>{details.phase}</span></div>
            <DecisionPlot state={selectedSnapshot.state} points={dataset} showTest={showTest} />
            <div className="plot-legend"><span><i className="legend-dot legend-dot--zero" />类别 0</span><span><i className="legend-dot legend-dot--one" />类别 1</span>{!showTest && <span><i className="legend-ring" />验证样本</span>}</div>
          </div>
          <div className="training-network-panel">
            <div className="training-panel-title"><div><strong>当前网络</strong><span>{selectedRun.spec.description}</span></div></div>
            <MiniNetwork spec={selectedRun.spec} phase={details.phase} />
            <div className="network-notation"><MathFormula>{'z_j^{[l]}=\\mathbf{w}_j^{[l]}\\cdot\\mathbf{a}^{[l-1]}+b_j^{[l]}'}</MathFormula><span>第 l 层第 j 个神经元</span></div>
          </div>
        </div>
        <ComparisonStrip runs={runs} epoch={visibleEpoch} selected={selectedModel} onSelect={setSelectedModel} showTest={showTest} />
      </section>

      <aside className="inspector training-inspector" aria-label="当前训练步骤计算">
        <div className="inspector-head"><div><span>EPOCH {String(details.epoch).padStart(2, '0')} / {EPOCHS}</span><strong>{details.phase}</strong></div><span className={`stage-dot training-stage-dot training-stage-dot--${details.phase}`} /></div>
        <div className="inspector-body">
          <div className="step-title"><small>{selectedRun.spec.name} · {modelShape(selectedRun.spec)}</small><h2>{copy.title}</h2><p className="step-subtitle">{copy.note}</p></div>
          <section className="training-metrics" aria-label="训练指标">
            <div><span>训练损失</span><strong>{selectedSnapshot.trainLoss.toFixed(3)}</strong></div>
            <div><span>验证损失</span><strong>{selectedSnapshot.validationLoss.toFixed(3)}</strong></div>
            <div><span>{showTest ? '测试准确率' : '训练准确率'}</span><strong>{formatPercent(showTest ? selectedRun.bestSnapshot.testAccuracy : selectedSnapshot.trainAccuracy)}</strong></div>
          </section>
          <section className="formula-block training-formula"><span className="section-label">当前计算</span><MathFormula display>{copy.formula}</MathFormula></section>
          <section className="training-loss-chart"><div><span className="section-label">损失下降曲线</span><small>当前显示至第 {visibleEpoch} 轮</small></div><LossSparkline snapshots={selectedRun.snapshots} epoch={visibleEpoch} /></section>
          <section className="training-best-result">
            <div><Gauge size={16} /><span><strong>验证集最佳轮次</strong><small>Epoch {selectedRun.bestEpoch}</small></span></div>
            <div><TestTube2 size={16} /><span><strong>最终测试准确率</strong><small>{formatPercent(selectedRun.bestSnapshot.testAccuracy)}</small></span></div>
          </section>
          <p className="depth-caveat">这个示例展示的是表达能力差异：单神经元只能画直线，隐藏层可以组合非线性边界。但在简单任务或小数据集上，更深的网络不一定泛化得更好。</p>
        </div>
      </aside>

      <footer className="timeline training-timeline">
        <div className="transport">
          <button type="button" onClick={() => { setStep(0); setPlaying(false) }} title="回到开头" aria-label="回到开头"><RotateCcw size={17} /></button>
          <button type="button" onClick={() => { setStep((current) => Math.max(0, current - 1)); setPlaying(false) }} disabled={step === 0} title="上一步" aria-label="上一步"><ChevronLeft size={19} /></button>
          <button type="button" onClick={() => { if (step === totalSteps) setStep(0); setPlaying((current) => !current) }} className="play-button" title={playing ? '暂停' : '播放'} aria-label={playing ? '暂停' : '播放'}>{playing ? <Pause size={18} /> : <Play size={18} fill="currentColor" />}</button>
          <button type="button" onClick={() => { setStep((current) => Math.min(totalSteps, current + 1)); setPlaying(false) }} disabled={step === totalSteps} title="下一步" aria-label="下一步"><ChevronRight size={19} /></button>
        </div>
        <div className="timeline-track">
          <div className="timeline-meta"><strong>{details.phase}</strong><span>{details.phase === '测试模型' ? '最终测试' : `Epoch ${details.epoch} · ${Math.max(0, details.phaseIndex + 1)} / ${PHASES.length}`}</span></div>
          <div className="range-wrap" style={{ '--progress': `${progress}%` } as CSSProperties}><input type="range" min="0" max={totalSteps} value={step} onInput={(event) => { setStep(Number(event.currentTarget.value)); setPlaying(false) }} onChange={(event) => { setStep(Number(event.currentTarget.value)); setPlaying(false) }} aria-label="训练动画进度" /></div>
          <div className="stage-labels" aria-hidden="true"><span>数据</span><span>前向</span><span>损失</span><span>反向</span><span>更新</span><span>验证</span><span>测试</span></div>
        </div>
        <div className="shortcut-hint"><kbd>←</kbd><kbd>→</kbd><span>{speed}× 播放</span></div>
      </footer>
    </main>
  )
}
