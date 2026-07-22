import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import katex from 'katex'
import {
  Activity,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Minus,
  Pause,
  Play,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react'
import { courseVideoUrl } from './content/catalog'

const StudySite = lazy(() => import('./components/StudySite'))
const TrainingDemo = lazy(() => import('./components/TrainingDemo'))

type Activation = 'sigmoid' | 'relu' | 'tanh'
type Loss = 'bce' | 'mse'
type DataMode = 'scalar' | 'vector' | 'batch'
type Phase = 'input' | 'init' | 'linear' | 'activation' | 'loss' | 'lossGrad' | 'backpropActivation' | 'backpropParams' | 'update'

type Config = {
  layers: number[]
  activation: Activation
  outputActivation: Activation
  loss: Loss
  learningRate: number
  dataMode: DataMode
}

type Tutorial = {
  id: string
  short: string
  mobileName: string
  name: string
  subtitle: string
  config: Config
}

type Variable = {
  symbol: string
  name: string
  value: string
  tone: 'data' | 'parameter' | 'activation' | 'gradient'
}

type Step = {
  phase: Phase
  layerIndex?: number
  stage: '前向传播' | '计算损失' | '反向传播' | '参数更新'
  title: string
  subtitle: string
  kicker: string
  formula: string
  substitution: string
  explanation: string
  variables: Variable[]
}

const tutorials: Tutorial[] = [
  {
    id: 'logistic',
    short: '01',
    mobileName: '逻辑回归',
    name: '逻辑回归',
    subtitle: '从一条决策边界开始',
    config: { layers: [1], activation: 'sigmoid', outputActivation: 'sigmoid', loss: 'bce', learningRate: 0.1, dataMode: 'scalar' },
  },
  {
    id: 'neuron',
    short: '02',
    mobileName: '单神经元',
    name: '单个神经元',
    subtitle: '线性组合与非线性激活',
    config: { layers: [1], activation: 'relu', outputActivation: 'relu', loss: 'mse', learningRate: 0.05, dataMode: 'vector' },
  },
  {
    id: 'shallow',
    short: '03',
    mobileName: '浅层',
    name: '浅层网络',
    subtitle: '隐藏层如何学习特征',
    config: { layers: [3, 1], activation: 'tanh', outputActivation: 'sigmoid', loss: 'bce', learningRate: 0.05, dataMode: 'vector' },
  },
  {
    id: 'deep',
    short: '04',
    mobileName: '深层',
    name: '深层网络',
    subtitle: '逐层抽象与链式法则',
    config: { layers: [4, 3, 2, 1], activation: 'relu', outputActivation: 'sigmoid', loss: 'bce', learningRate: 0.01, dataMode: 'batch' },
  },
  {
    id: 'training',
    short: '05',
    mobileName: '训练',
    name: '训练演示',
    subtitle: '在模拟数据上观察模型学习',
    config: { layers: [6, 4, 1], activation: 'tanh', outputActivation: 'sigmoid', loss: 'bce', learningRate: 0.18, dataMode: 'batch' },
  },
]

const activationLabels: Record<Activation, string> = {
  sigmoid: 'Sigmoid',
  relu: 'ReLU',
  tanh: 'Tanh',
}

const lossLabels: Record<Loss, string> = {
  bce: '二元交叉熵 BCE',
  mse: '均方误差 MSE',
}

const copyConfig = (config: Config): Config => ({ ...config, layers: [...config.layers] })

function MathFormula({ children, display = false }: { children: string; display?: boolean }) {
  const html = useMemo(
    () => katex.renderToString(children, { throwOnError: false, displayMode: display, strict: false }),
    [children, display],
  )
  return <span className={display ? 'math math--display' : 'math'} dangerouslySetInnerHTML={{ __html: html }} />
}

function StepHeading({ step }: { step: Step }) {
  const layer = (step.layerIndex ?? 0) + 1

  if (step.phase === 'input') return <>输入层 · 定义 <MathFormula>{'a^{[0]}'}</MathFormula></>
  if (step.phase === 'init') return <>参数初始化 · 设置 <MathFormula>{'W'}</MathFormula> 与 <MathFormula>{'b'}</MathFormula></>
  if (step.phase === 'linear') return <>第 {layer} 层 · 计算 <MathFormula>{`z^{[${layer}]}`}</MathFormula></>
  if (step.phase === 'activation') {
    return step.title.startsWith('输出层')
      ? <>输出层 · 生成预测 <MathFormula>{'\\hat y'}</MathFormula></>
      : <>第 {layer} 层 · 计算 <MathFormula>{`a^{[${layer}]}`}</MathFormula></>
  }
  if (step.phase === 'loss') return <>损失计算 · 求出 <MathFormula>{'\\mathcal{L}(\\hat y,y)'}</MathFormula></>
  if (step.phase === 'lossGrad') return <>输出梯度 · 计算 <MathFormula>{'dA^{[L]}'}</MathFormula></>
  if (step.phase === 'backpropActivation') return <>第 {layer} 层反传 · 计算 <MathFormula>{`dZ^{[${layer}]}`}</MathFormula></>
  if (step.phase === 'backpropParams') {
    return <>第 {layer} 层反传 · 求 <MathFormula>{`dW^{[${layer}]}`}</MathFormula>、<MathFormula>{`db^{[${layer}]}`}</MathFormula> 与 <MathFormula>{`dA^{[${layer - 1}]}`}</MathFormula></>
  }
  return <>第 {layer} 层更新 · 修改 <MathFormula>{`W^{[${layer}]}`}</MathFormula> 与 <MathFormula>{`b^{[${layer}]}`}</MathFormula></>
}

function inputDetails(mode: DataMode) {
  if (mode === 'scalar') {
    return {
      formula: 'x = 0.80,\\qquad y=1',
      substitution: 'x\\in\\mathbb{R}\\quad\\longrightarrow\\quad \\text{一个样本、一个特征}',
      value: '0.80',
      shape: '标量 · 1 个样本 × 1 个特征',
      inputCount: 1,
    }
  }
  if (mode === 'vector') {
    return {
      formula: '\\mathbf{x}=\\begin{bmatrix}0.8\\\\0.3\\\\0.6\\end{bmatrix}\\in\\mathbb{R}^{3},\\qquad y=1',
      substitution: '\\mathbf{x}\\in\\mathbb{R}^{n_x}\\quad(n_x=3)\\quad\\longrightarrow\\quad \\text{一个样本、三个特征}',
      value: '[0.8, 0.3, 0.6]ᵀ',
      shape: '向量 · 1 个样本 × 3 个特征',
      inputCount: 3,
    }
  }
  return {
    formula: '\\mathbf{X}=\\begin{bmatrix}0.8&0.3&0.6\\\\0.2&0.9&0.4\\\\0.7&0.5&0.1\\end{bmatrix}\\in\\mathbb{R}^{3\\times3}',
    substitution: '\\mathbf{X}\\in\\mathbb{R}^{m\\times n_x}\\quad(m=3,n_x=3)\\quad\\longrightarrow\\quad \\text{三个样本组成一批}',
    value: '3 × 3',
    shape: '矩阵 · 3 个样本 × 3 个特征',
    inputCount: 3,
  }
}

function buildSteps(config: Config): Step[] {
  const input = inputDetails(config.dataMode)
  const isBatch = config.dataMode === 'batch'
  const lastLayer = config.layers.length
  const steps: Step[] = [
    {
      phase: 'input',
      stage: '前向传播',
      title: '输入层 · 定义 a⁽⁰⁾',
      subtitle: '把样本 x 作为网络第 0 层的激活值，送入第 1 层。',
      kicker: '步骤 1 · 输入表示',
      formula: config.dataMode === 'batch' ? '\\mathbf{A}^{[0]}=\\mathbf{X}' : config.dataMode === 'scalar' ? 'a^{[0]}=x' : '\\mathbf{a}^{[0]}=\\mathbf{x}',
      substitution: `${input.formula}\\qquad ${input.substitution}`,
      explanation: 'a⁽⁰⁾不是神经元计算的结果，而是为了统一每一层写法，给原始输入 x 起的层级名称。后续第 l 层都接收 a⁽ˡ⁻¹⁾。',
      variables: [
        { symbol: config.dataMode === 'batch' ? '\\mathbf{A}^{[0]}=\\mathbf{X}' : config.dataMode === 'scalar' ? 'a^{[0]}=x' : '\\mathbf{a}^{[0]}=\\mathbf{x}', name: '第 0 层激活值（原始输入）', value: input.value, tone: 'data' },
        { symbol: config.dataMode === 'batch' ? '\\mathbf{y}' : 'y', name: '真实标签', value: config.dataMode === 'batch' ? '[1, 0, 1]ᵀ' : '1', tone: 'data' },
        { symbol: 'n_x', name: '输入特征数', value: String(input.inputCount), tone: 'data' },
      ],
    },
    {
      phase: 'init',
      stage: '前向传播',
      title: '参数初始化 · 设置 W 与 b',
      subtitle: '为每层神经元准备权重和偏置，前向计算从这些参数开始。',
      kicker: '步骤 2 · 参数准备',
      formula: '\\mathbf{W}^{[l]}\\in\\mathbb{R}^{n_l\\times n_{l-1}},\\qquad \\mathbf{b}^{[l]}\\in\\mathbb{R}^{n_l}',
      substitution: `\\mathbf{W}^{[1]}\\in\\mathbb{R}^{${config.layers[0]}\\times${input.inputCount}},\\qquad \\mathbf{b}^{[1]}=\\mathbf{0}`,
      explanation: '权重决定每个输入的影响方向与强度，偏置允许激活函数整体平移。这里用固定示例值，便于逐步复算。',
      variables: [
        { symbol: '\\mathbf{W}^{[l]}', name: `第 l 层权重`, value: `${config.layers[0]} × ${input.inputCount}`, tone: 'parameter' },
        { symbol: '\\mathbf{b}^{[l]}', name: '第 l 层偏置', value: '初始为 0', tone: 'parameter' },
        { symbol: 'n_l', name: '第 l 层神经元数', value: config.layers.join(' → '), tone: 'activation' },
      ],
    },
  ]

  config.layers.forEach((count, layerIndex) => {
    const layer = layerIndex + 1
    const previous = layerIndex === 0
      ? config.dataMode === 'scalar' ? 'x' : config.dataMode === 'vector' ? '\\mathbf{x}' : '\\mathbf{X}'
      : isBatch ? `\\mathbf{A}^{[${layerIndex}]}` : `\\mathbf{a}^{[${layerIndex}]}`
    const z = isBatch ? `\\mathbf{Z}^{[${layer}]}` : count === 1 ? `z^{[${layer}]}` : `\\mathbf{z}^{[${layer}]}`
    const a = isBatch ? `\\mathbf{A}^{[${layer}]}` : count === 1 ? `a^{[${layer}]}` : `\\mathbf{a}^{[${layer}]}`
    const activation = layerIndex === config.layers.length - 1 ? config.outputActivation : config.activation
    const numericZ = layerIndex === 0 ? (config.dataMode === 'scalar' ? '0.72' : '[0.52, -0.18, 0.31]ᵀ') : layerIndex === config.layers.length - 1 ? '0.67' : '[0.41, 0.12]ᵀ'
    const numericA = activation === 'sigmoid' ? (count === 1 ? '0.66' : '[0.63, 0.46, 0.58]ᵀ') : activation === 'relu' ? '[0.52, 0, 0.31]ᵀ' : '[0.48, -0.18, 0.30]ᵀ'

    steps.push({
      phase: 'linear',
      layerIndex,
      stage: '前向传播',
      title: `第 ${layer} 层 · 计算 z⁽${layer}⁾`,
      subtitle: `将 a⁽${layer - 1}⁾ 输入第 ${layer} 层，经过 W⁽${layer}⁾ 与 b⁽${layer}⁾ 的线性映射得到 z⁽${layer}⁾。`,
      kicker: `前向 · 聚焦第 ${layer} 层第 1 个神经元`,
      formula: isBatch
        ? `${z}=${previous}\\left(\\mathbf{W}^{[${layer}]}\\right)^\\top+\\mathbf{1}\\left(\\mathbf{b}^{[${layer}]}\\right)^\\top`
        : `${z}=\\mathbf{W}^{[${layer}]}${previous}+\\mathbf{b}^{[${layer}]}`,
      substitution: `${z}=${numericZ}`,
      explanation: '每个神经元都先把上一层输出按权重相加，再加偏置。此时仍是线性变换，还不能组合出弯曲的决策边界。',
      variables: [
        { symbol: previous, name: layerIndex === 0 ? '本层输入' : '上一层激活值', value: layerIndex === 0 ? input.value : '上一层输出', tone: 'data' },
        { symbol: `\\mathbf{W}^{[${layer}]}`, name: `第 ${layer} 层权重`, value: `${count} × ${layerIndex === 0 ? input.inputCount : config.layers[layerIndex - 1]}`, tone: 'parameter' },
        { symbol: z, name: '激活前的线性结果', value: numericZ.replace('\\mathrm', ''), tone: 'activation' },
      ],
    })

    steps.push({
      phase: 'activation',
      layerIndex,
      stage: '前向传播',
      title: layer === lastLayer ? '输出层 · 生成预测 ŷ' : `第 ${layer} 层 · 计算 a⁽${layer}⁾`,
      subtitle: layer === lastLayer
        ? `将 z⁽${layer}⁾ 激活为 a⁽${layer}⁾，最后一层的 a⁽${layer}⁾ 就是模型预测 ŷ。`
        : `将 z⁽${layer}⁾ 通过 ${activationLabels[activation]} 得到 a⁽${layer}⁾，再作为第 ${layer + 1} 层的输入。`,
      kicker: `前向 · ${activationLabels[activation]} 激活`,
      formula: layer === lastLayer
        ? `\\hat y=a^{[L]}=g(z^{[L]}),\\qquad L=${lastLayer}`
        : `${a}=g(${z}),\\qquad g=${activation === 'sigmoid' ? '\\sigma' : activation === 'relu' ? '\\operatorname{ReLU}' : '\\tanh'}`,
      substitution: activation === 'sigmoid'
        ? `\\sigma(z)=\\frac{1}{1+e^{-z}}\\quad\\Longrightarrow\\quad ${a}=${numericA}`
        : activation === 'relu'
          ? `\\operatorname{ReLU}(z)=\\max(0,z)\\quad\\Longrightarrow\\quad ${a}=${numericA}`
          : `\\tanh(z)=\\frac{e^z-e^{-z}}{e^z+e^{-z}}\\quad\\Longrightarrow\\quad ${a}=${numericA}`,
      explanation: '非线性激活决定哪些信号继续向前传。没有这一步，多层线性变换仍然等价于一层线性变换。',
      variables: [
        { symbol: z, name: '激活前值', value: numericZ, tone: 'activation' },
        { symbol: 'g', name: '激活函数', value: activationLabels[activation], tone: 'activation' },
        { symbol: a, name: '本层输出', value: numericA, tone: 'activation' },
      ],
    })
  })

  const outputSymbol = isBatch ? '\\hat{\\mathbf{y}}' : '\\hat y'
  steps.push({
    phase: 'loss',
    layerIndex: config.layers.length - 1,
    stage: '计算损失',
    title: '损失计算 · 求出 ℒ(ŷ, y)',
    subtitle: '将最后一层输出 a⁽ᴸ⁾ 当作预测 ŷ，与真实标签 y 比较。',
    kicker: `预测 ŷ = a⁽${lastLayer}⁾ · ${lossLabels[config.loss]}`,
    formula: config.loss === 'bce'
      ? isBatch
        ? '\\mathcal{L}=-\\frac1m\\sum_{i=1}^{m}\\left[y_i\\log\\hat y_i+(1-y_i)\\log(1-\\hat y_i)\\right]'
        : '\\mathcal{L}=-\\left[y\\log\\hat y+(1-y)\\log(1-\\hat y)\\right]'
      : isBatch ? '\\mathcal{L}=\\frac1m\\sum_{i=1}^{m}(\\hat y_i-y_i)^2' : '\\mathcal{L}=(\\hat y-y)^2',
    substitution: config.loss === 'bce'
      ? '-[1\\log(0.66)+0\\log(0.34)]=0.416'
      : '(0.66-1)^2=0.116',
    explanation: '损失函数把“预测得有多错”压缩成一个标量。训练的目标，就是让这个标量逐轮变小。',
    variables: [
      { symbol: outputSymbol, name: '模型预测', value: isBatch ? '[0.66, 0.42, 0.71]ᵀ' : '0.66', tone: 'activation' },
      { symbol: isBatch ? '\\mathbf{y}' : 'y', name: '真实答案', value: isBatch ? '[1, 0, 1]ᵀ' : '1', tone: 'data' },
      { symbol: '\\mathcal{L}', name: '本轮损失', value: config.loss === 'bce' ? '0.416' : '0.116', tone: 'gradient' },
    ],
  })

  steps.push({
    phase: 'lossGrad',
    layerIndex: config.layers.length - 1,
    stage: '反向传播',
    title: '输出梯度 · 计算 dA⁽ᴸ⁾',
    subtitle: '先求损失对最后一层激活值的导数，得到反向传播的起点 dA⁽ᴸ⁾。',
    kicker: '反向起点 · ℒ → dA⁽ᴸ⁾',
    formula: config.loss === 'mse'
      ? 'dA^{[L]}=\\frac{\\partial\\mathcal{L}}{\\partial A^{[L]}}=2(A^{[L]}-y)'
      : 'dA^{[L]}=\\frac{\\partial\\mathcal{L}}{\\partial A^{[L]}}=-\\frac{y}{A^{[L]}}+\\frac{1-y}{1-A^{[L]}}',
    substitution: config.loss === 'bce' ? 'dA^{[L]}=-\\frac{1}{0.66}=-1.515' : 'dA^{[L]}=2(0.66-1)=-0.68',
    explanation: '这里先保留 dA⁽ᴸ⁾，下一步再让它穿过输出层激活函数得到 dZ⁽ᴸ⁾。这样可以清楚看到链式法则的两个局部环节。',
    variables: [
      { symbol: 'A^{[L]}=\\hat y', name: '最后一层激活值（预测）', value: '0.66', tone: 'activation' },
      { symbol: 'dA^{[L]}', name: '损失对预测的梯度', value: config.loss === 'bce' ? '-1.515' : '-0.68', tone: 'gradient' },
      { symbol: 'L', name: '网络最后一层', value: String(config.layers.length), tone: 'activation' },
    ],
  })

  for (let layerIndex = config.layers.length - 1; layerIndex >= 0; layerIndex -= 1) {
    const layer = layerIndex + 1
    const prev = layerIndex === 0 ? (isBatch ? '\\mathbf{X}' : config.dataMode === 'scalar' ? 'x' : '\\mathbf{x}') : isBatch ? `\\mathbf{A}^{[${layerIndex}]}` : `\\mathbf{a}^{[${layerIndex}]}`
    const activation = layerIndex === config.layers.length - 1 ? config.outputActivation : config.activation
    steps.push({
      phase: 'backpropActivation',
      layerIndex,
      stage: '反向传播',
      title: `第 ${layer} 层反传 · 计算 dZ⁽${layer}⁾`,
      subtitle: `让 dA⁽${layer}⁾ 穿过 ${activationLabels[activation]} 的局部导数，得到线性部分的误差信号 dZ⁽${layer}⁾。`,
      kicker: `链式法则 · dA⁽${layer}⁾ → dZ⁽${layer}⁾`,
      formula: `d\\mathbf{Z}^{[${layer}]}=d\\mathbf{A}^{[${layer}]}\\odot g'(\\mathbf{Z}^{[${layer}]})`,
      substitution: layer === lastLayer && config.loss === 'bce' && config.outputActivation === 'sigmoid'
        ? `dZ^{[${layer}]}=(-1.515)\\times 0.66(1-0.66)=-0.34`
        : `dZ^{[${layer}]}=dA^{[${layer}]}\\odot g'(Z^{[${layer}]})`,
      explanation: '激活函数也参与了前向计算，因此反向时必须乘上它的导数。对于 Sigmoid 与 BCE 的组合，化简后恰好得到 ŷ−y。',
      variables: [
        { symbol: `d\\mathbf{A}^{[${layer}]}`, name: '从后一环节传来的梯度', value: layer === lastLayer ? (config.loss === 'bce' ? '-1.515' : '-0.68') : '由后一层算出', tone: 'gradient' },
        { symbol: `g'(\\mathbf{Z}^{[${layer}]})`, name: '本层激活函数导数', value: activationLabels[activation], tone: 'activation' },
        { symbol: `d\\mathbf{Z}^{[${layer}]}`, name: '本层线性输出梯度', value: layer === lastLayer ? '-0.34' : '局部乘积', tone: 'gradient' },
      ],
    })

    steps.push({
      phase: 'backpropParams',
      layerIndex,
      stage: '反向传播',
      title: `第 ${layer} 层反传 · 求 dW、db 与 dA⁽${layer - 1}⁾`,
      subtitle: `由 dZ⁽${layer}⁾ 同时求出本层参数梯度，并生成传给第 ${layer - 1} 层的 dA⁽${layer - 1}⁾。`,
      kicker: '梯度分流 · 参数梯度 + 上一层梯度',
      formula: isBatch
        ? `\\begin{aligned}d\\mathbf{W}^{[${layer}]}&=\\frac1m(d\\mathbf{Z}^{[${layer}]})^\\top${prev}\\\\d\\mathbf{b}^{[${layer}]}&=\\frac1m\\sum_i d\\mathbf{Z}^{[${layer}]}_i\\\\d\\mathbf{A}^{[${layer - 1}]}&=d\\mathbf{Z}^{[${layer}]}\\mathbf{W}^{[${layer}]}\\end{aligned}`
        : `\\begin{aligned}d\\mathbf{W}^{[${layer}]}&=d\\mathbf{z}^{[${layer}]}(${prev})^\\top\\\\d\\mathbf{b}^{[${layer}]}&=d\\mathbf{z}^{[${layer}]}\\\\d\\mathbf{a}^{[${layer - 1}]}&=(\\mathbf{W}^{[${layer}]})^\\top d\\mathbf{z}^{[${layer}]}\\end{aligned}`,
      substitution: `d\\mathbf{W}^{[${layer}]}=[-0.27,-0.10,-0.20],\\quad d\\mathbf{b}^{[${layer}]}=-0.34`,
      explanation: 'dW 与 db 用于更新本层参数；dA⁽ˡ⁻¹⁾不更新参数，而是携带损失的影响继续向前一层传播。',
      variables: [
        { symbol: `d\\mathbf{W}^{[${layer}]}`, name: '本层权重梯度', value: '与 W 同形', tone: 'gradient' },
        { symbol: `d\\mathbf{b}^{[${layer}]}`, name: '本层偏置梯度', value: '与 b 同形', tone: 'gradient' },
        { symbol: `d\\mathbf{A}^{[${layer - 1}]}`, name: layer === 1 ? '输入梯度（反传终点）' : '送入上一层的梯度', value: layer === 1 ? '无需继续反传' : `进入第 ${layer - 1} 层`, tone: 'gradient' },
      ],
    })

    steps.push({
      phase: 'update',
      layerIndex,
      stage: '参数更新',
      title: `第 ${layer} 层更新 · 修改 W⁽${layer}⁾ 与 b⁽${layer}⁾`,
      subtitle: layer === 1
        ? '用学习率缩放梯度并更新第 1 层参数，本轮所有层的参数更新完成。'
        : `用学习率缩放 dW⁽${layer}⁾、db⁽${layer}⁾ 更新本层参数；随后 dA⁽${layer - 1}⁾ 进入第 ${layer - 1} 层。`,
      kicker: `梯度下降 · 学习率 α = ${config.learningRate}`,
      formula: `\\mathbf{W}^{[${layer}]}\\leftarrow\\mathbf{W}^{[${layer}]}-\\alpha d\\mathbf{W}^{[${layer}]},\\qquad\\mathbf{b}^{[${layer}]}\\leftarrow\\mathbf{b}^{[${layer}]}-\\alpha d\\mathbf{b}^{[${layer}]}`,
      substitution: `w_{new}=0.90-${config.learningRate}\\times(-0.27)=${(0.9 + config.learningRate * 0.27).toFixed(3)}`,
      explanation: '减号让参数沿损失下降方向移动，学习率决定移动幅度。本层更新完成后，反向信号继续处理上一层。',
      variables: [
        { symbol: '\\alpha', name: '学习率', value: String(config.learningRate), tone: 'parameter' },
        { symbol: `d\\mathbf{W}^{[${layer}]},d\\mathbf{b}^{[${layer}]}`, name: '本层参数梯度', value: '-0.27 … / -0.34', tone: 'gradient' },
        { symbol: `\\mathbf{W}^{[${layer}]}_{new},\\mathbf{b}^{[${layer}]}_{new}`, name: '更新后的本层参数', value: (0.9 + config.learningRate * 0.27).toFixed(3), tone: 'parameter' },
      ],
    })
  }

  return steps
}

function SvgIndexedLabel({
  x,
  y,
  base,
  layer,
  index,
  className,
  suffix,
}: {
  x: number
  y: number
  base: string
  layer?: number
  index?: number
  className: string
  suffix?: string
}) {
  return (
    <text x={x} y={y} textAnchor="middle" className={className}>
      <tspan>{base}</tspan>
      {layer !== undefined && <tspan className="svg-index svg-index--sup" baselineShift="super">[{layer}]</tspan>}
      {index !== undefined && <tspan className="svg-index svg-index--sub" baselineShift="sub">{index}</tspan>}
      {suffix && <tspan className="svg-label-suffix">{suffix}</tspan>}
    </text>
  )
}

function NetworkCanvas({ config, step }: { config: Config; step: Step }) {
  const inputCount = inputDetails(config.dataMode).inputCount
  const columns = [inputCount, ...config.layers]
  const width = 820
  const height = 430
  const xGap = width / (columns.length + 1)
  const positions = columns.map((count, col) => {
    const usable = Math.min(280, Math.max(80, (count - 1) * 68))
    const start = height / 2 - usable / 2
    return Array.from({ length: count }, (_, row) => ({
      x: xGap * (col + 1),
      y: count === 1 ? height / 2 : start + row * (usable / (count - 1)),
    }))
  })
  const activeColumn = step.layerIndex === undefined ? (step.phase === 'input' ? 0 : -1) : step.layerIndex + 1
  const flowClass = ['backpropActivation', 'backpropParams', 'lossGrad'].includes(step.phase)
    ? 'edge--backward'
    : ['linear', 'activation'].includes(step.phase) ? 'edge--forward' : ''

  return (
    <div className="network-wrap" aria-label="神经网络结构动画">
      <svg className="network-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${config.layers.length} 层神经网络，当前步骤：${step.title}`}>
        <defs>
          <marker id="arrow-forward" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" className="arrow-forward" />
          </marker>
          <marker id="arrow-back" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" className="arrow-back" />
          </marker>
        </defs>
        {positions.slice(0, -1).map((column, col) =>
          column.flatMap((from, fromIndex) =>
            positions[col + 1].map((to, toIndex) => (
              <line
                key={`${col}-${fromIndex}-${toIndex}`}
                x1={from.x + 31}
                y1={from.y}
                x2={to.x - 31}
                y2={to.y}
                className={`network-edge ${activeColumn === col + 1 && toIndex === 0 ? flowClass : ''} ${activeColumn === col + 1 && toIndex === 0 ? 'edge--active' : ''}`}
                markerEnd={activeColumn === col + 1 && toIndex === 0 && flowClass === 'edge--forward' ? 'url(#arrow-forward)' : undefined}
                markerStart={activeColumn === col + 1 && toIndex === 0 && flowClass === 'edge--backward' ? 'url(#arrow-back)' : undefined}
              />
            )),
          ),
        )}
        {positions.map((column, col) =>
          column.map((point, row) => {
            const layerActive = col === activeColumn
            const isOutput = col === columns.length - 1
            const isInput = col === 0
            const focused = layerActive && (isInput || row === 0)
            return (
              <g key={`${col}-${row}`} className={`network-node ${focused ? 'node--active node--focused' : ''} ${layerActive && !focused ? 'node--deemphasized' : ''} ${isInput ? 'node--input' : ''} ${isOutput ? 'node--output' : ''}`}>
                <rect x={point.x - 31} y={point.y - 24} width="62" height="48" rx="6" className="node-ring" />
                {isInput ? (
                  <>
                    <SvgIndexedLabel x={point.x} y={point.y - 7} base="x" index={row + 1} className="node-input-source" />
                    <line x1={point.x - 23} y1={point.y} x2={point.x + 23} y2={point.y} className="node-divider" />
                    <SvgIndexedLabel x={point.x} y={point.y + 15} base="a" layer={0} index={row + 1} className="node-value" />
                  </>
                ) : (
                  <>
                    <SvgIndexedLabel x={point.x - 17} y={point.y - 8} base="w" layer={col} index={row + 1} className="node-param" />
                    <SvgIndexedLabel x={point.x + 17} y={point.y - 8} base="b" layer={col} index={row + 1} className="node-param" />
                    <line x1={point.x - 23} y1={point.y} x2={point.x + 23} y2={point.y} className="node-divider" />
                    <SvgIndexedLabel x={point.x - 16} y={point.y + 15} base="z" layer={col} index={row + 1} className="node-value" />
                    <text x={point.x} y={point.y + 14} textAnchor="middle" className="node-arrow">→</text>
                    <SvgIndexedLabel x={point.x + 16} y={point.y + 15} base="a" layer={col} index={row + 1} className="node-value" />
                  </>
                )}
                {isOutput && <SvgIndexedLabel x={point.x} y={point.y + 38} base="a" layer={config.layers.length} index={row + 1} suffix=" = ŷ" className="focus-label" />}
              </g>
            )
          }),
        )}
        {positions.map((column, col) => (
          <g key={`label-${col}`}>
            <text x={column[0].x} y="35" textAnchor="middle" className="layer-label">
              {col === 0 ? '输入' : col === columns.length - 1 ? '输出层' : `隐藏层 ${col}`}
            </text>
            <text x={column[0].x} y="55" textAnchor="middle" className="layer-shape">
              {col === 0 ? `${columns[col]} 个特征` : `${columns[col]} 个神经元`}
            </text>
          </g>
        ))}
      </svg>
      {step.phase === 'loss' && <div className="loss-badge"><span>ℒ</span><strong>{config.loss === 'bce' ? '0.416' : '0.116'}</strong></div>}
      {step.phase === 'update' && <div className="update-badge"><RotateCcw size={14} /> 第 {(step.layerIndex ?? 0) + 1} 层 W、b 已更新</div>}
    </div>
  )
}

function NeuronFocus({ config, step }: { config: Config; step: Step }) {
  const layer = (step.layerIndex ?? 0) + 1
  const previous = step.layerIndex === 0 ? '\\mathbf{a}^{[0]}=\\mathbf{x}' : `\\mathbf{a}^{[${layer - 1}]}`
  const tokens: Array<{ formula: string; label: string; tone: string }> = step.phase === 'input'
    ? [
        { formula: 'x', label: '原始输入', tone: 'data' },
        { formula: 'a^{[0]}', label: '第 0 层激活', tone: 'activation' },
      ]
    : step.phase === 'init'
      ? [
          { formula: '\\mathbf{w}^{[l]}_1', label: '第 1 个神经元的权重', tone: 'parameter' },
          { formula: 'b^{[l]}_1', label: '第 1 个神经元的偏置', tone: 'parameter' },
        ]
      : step.phase === 'linear'
        ? [
            { formula: previous, label: '本层输入', tone: 'data' },
            { formula: `\\mathbf{w}^{[${layer}]}_1,b^{[${layer}]}_1`, label: '第 1 个神经元的线性映射', tone: 'parameter' },
            { formula: `z^{[${layer}]}_1`, label: '第 1 个神经元的激活前值', tone: 'activation' },
          ]
        : step.phase === 'activation'
          ? [
              { formula: `z^{[${layer}]}_1`, label: '第 1 个神经元的激活前值', tone: 'parameter' },
              { formula: 'g(z)', label: activationLabels[layer === config.layers.length ? config.outputActivation : config.activation], tone: 'activation' },
              { formula: layer === config.layers.length ? `a^{[${layer}]}_1=\\hat y` : `a^{[${layer}]}_1`, label: layer === config.layers.length ? '模型预测' : '下一层输入的一部分', tone: 'activation' },
            ]
          : step.phase === 'loss'
            ? [
                { formula: 'a^{[L]}=\\hat y', label: '模型预测', tone: 'activation' },
                { formula: 'y', label: '真实标签', tone: 'data' },
                { formula: '\\mathcal{L}(\\hat y,y)', label: '标量损失', tone: 'gradient' },
              ]
            : step.phase === 'lossGrad'
              ? [
                  { formula: '\\mathcal{L}', label: '损失', tone: 'gradient' },
                  { formula: '\\partial/\\partial A^{[L]}', label: '对预测求导', tone: 'gradient' },
                  { formula: 'dA^{[L]}', label: '反向起点', tone: 'gradient' },
                ]
              : step.phase === 'backpropActivation'
                ? [
                    { formula: `da^{[${layer}]}_1`, label: '第 1 个神经元的上游梯度', tone: 'gradient' },
                    { formula: `g'(z^{[${layer}]}_1)`, label: '该神经元的激活导数', tone: 'activation' },
                    { formula: `dz^{[${layer}]}_1`, label: '该神经元的线性梯度', tone: 'gradient' },
                  ]
                : step.phase === 'backpropParams'
                  ? [
                      { formula: `dz^{[${layer}]}_1`, label: '第 1 个神经元的误差信号', tone: 'gradient' },
                      { formula: `d\\mathbf{w}^{[${layer}]}_1`, label: '更新该神经元的权重', tone: 'gradient' },
                      { formula: `db^{[${layer}]}_1`, label: '更新该神经元的偏置', tone: 'gradient' },
                      { formula: `d\\mathbf{a}^{[${layer - 1}]}`, label: layer === 1 ? '反传到输入' : '汇总后进入上一层', tone: 'gradient' },
                    ]
                  : [
                      { formula: `\\mathbf{w}^{[${layer}]}_1,b^{[${layer}]}_1`, label: '该神经元的旧参数', tone: 'parameter' },
                      { formula: `\\alpha(d\\mathbf{w}^{[${layer}]}_1,db^{[${layer}]}_1)`, label: '学习率 × 梯度', tone: 'gradient' },
                      { formula: `\\mathbf{w}^{[${layer}]}_{1,new},b^{[${layer}]}_{1,new}`, label: layer === 1 ? '本轮更新完成' : `继续反传 dA^{[${layer - 1}]}`, tone: 'parameter' },
                    ]

  return (
    <div className={`focus-lens focus-lens--${step.stage === '反向传播' ? 'backward' : 'forward'}`} aria-label="聚焦神经元的计算路径">
      <div className="focus-caption">
        <span>{step.layerIndex === undefined ? '输入映射' : `聚焦 · 第 ${layer} 层第 1 个神经元`}</span>
        <strong>{step.phase === 'backpropParams' ? '梯度在这里分成三路' : step.phase === 'update' ? '本层立即更新，然后继续向前一层' : '当前信号路径'}</strong>
      </div>
      <div className="focus-flow">
        {tokens.map((token, index) => (
          <div className="focus-token-wrap" key={`${token.formula}-${index}`}>
            {index > 0 && <ChevronRight size={15} />}
            <div className={`focus-token focus-token--${token.tone}`}>
              <MathFormula>{token.formula}</MathFormula>
              <small>{token.label}</small>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

function Stepper({ value, min, max, onChange, label }: { value: number; min: number; max: number; onChange: (value: number) => void; label: string }) {
  return (
    <div className="stepper">
      <button type="button" onClick={() => onChange(Math.max(min, value - 1))} disabled={value <= min} aria-label={`减少${label}`} title={`减少${label}`}><Minus size={15} /></button>
      <strong>{value}</strong>
      <button type="button" onClick={() => onChange(Math.min(max, value + 1))} disabled={value >= max} aria-label={`增加${label}`} title={`增加${label}`}><Plus size={15} /></button>
    </div>
  )
}

function SettingsPanel({ config, onChange }: { config: Config; onChange: (config: Config) => void }) {
  const update = (patch: Partial<Config>) => onChange({ ...config, ...patch })
  const setLayerCount = (count: number) => {
    const next = [...config.layers]
    while (next.length < count) next.splice(next.length - 1, 0, 3)
    while (next.length > count) next.splice(Math.max(0, next.length - 2), 1)
    update({ layers: next })
  }
  const setLayerNeurons = (index: number, value: number) => {
    const next = [...config.layers]
    next[index] = value
    update({ layers: next })
  }

  return (
    <aside className="settings-panel" aria-label="网络设置">
      <div className="panel-heading">
        <SlidersHorizontal size={17} />
        <div><h2>实验设置</h2><p>修改后将从第 1 步重新开始</p></div>
      </div>

      <section className="control-section">
        <div className="control-label"><span>数据形状</span><small>{inputDetails(config.dataMode).shape}</small></div>
        <div className="segmented segmented--three" role="group" aria-label="数据形状">
          {([
            ['scalar', 'x', '标量'],
            ['vector', '\\mathbf{x}', '向量'],
            ['batch', '\\mathbf{X}', '矩阵'],
          ] as const).map(([value, symbol, label]) => (
            <button key={value} type="button" className={config.dataMode === value ? 'selected' : ''} onClick={() => update({ dataMode: value })} aria-pressed={config.dataMode === value}>
              <span className="data-shape-symbol" aria-hidden="true"><MathFormula>{symbol}</MathFormula></span>
              <span>{label}</span>
            </button>
          ))}
        </div>
      </section>

      <section className="control-section">
        <div className="control-row">
          <label>网络层数 <CircleHelp size={13} aria-hidden="true" /></label>
          <Stepper value={config.layers.length} min={1} max={4} onChange={setLayerCount} label="网络层数" />
        </div>
        <div className="layer-controls">
          {config.layers.map((count, index) => (
            <div className="layer-control" key={index}>
              <div><span>{index === config.layers.length - 1 ? '输出层' : `隐藏层 ${index + 1}`}</span><strong>{count}</strong></div>
              <input type="range" min="1" max="6" value={count} onChange={(event) => setLayerNeurons(index, Number(event.target.value))} aria-label={`第 ${index + 1} 层神经元数量`} />
            </div>
          ))}
        </div>
      </section>

      <section className="control-section control-fields">
        <label>隐藏层激活函数
          <select value={config.activation} onChange={(event) => update({ activation: event.target.value as Activation })}>
            <option value="relu">ReLU</option><option value="sigmoid">Sigmoid</option><option value="tanh">Tanh</option>
          </select>
        </label>
        <label>输出层激活函数
          <select value={config.outputActivation} onChange={(event) => update({ outputActivation: event.target.value as Activation })}>
            <option value="sigmoid">Sigmoid</option><option value="relu">ReLU</option><option value="tanh">Tanh</option>
          </select>
        </label>
        <label>损失函数
          <select value={config.loss} onChange={(event) => update({ loss: event.target.value as Loss })}>
            <option value="bce">二元交叉熵 BCE</option><option value="mse">均方误差 MSE</option>
          </select>
        </label>
        <label>学习率 <span className="value-chip">{config.learningRate}</span>
          <input type="range" min="0.001" max="0.2" step="0.001" value={config.learningRate} onChange={(event) => update({ learningRate: Number(event.target.value) })} />
        </label>
      </section>
    </aside>
  )
}

function Inspector({ step, index, total }: { step: Step; index: number; total: number }) {
  return (
    <aside className="inspector" aria-label="当前步骤计算">
      <div className="inspector-head">
        <div><span>STEP {String(index + 1).padStart(2, '0')} / {String(total).padStart(2, '0')}</span><strong>{step.stage}</strong></div>
        <span className={`stage-dot stage-dot--${step.phase}`} aria-hidden="true" />
      </div>
      <div className="inspector-body">
        <div className="step-title">
          <small>{step.kicker}</small>
          <h2><StepHeading step={step} /></h2>
          <p className="step-subtitle">{step.subtitle}</p>
          <p className="step-explanation">{step.explanation}</p>
        </div>
        <section className="formula-block">
          <span className="section-label">通用公式</span>
          <MathFormula display>{step.formula}</MathFormula>
        </section>
        <section className="formula-block formula-block--example">
          <span className="section-label">代入本例</span>
          <MathFormula display>{step.substitution}</MathFormula>
        </section>
        <section className="variables">
          <span className="section-label">变量字典</span>
          {step.variables.map((variable, variableIndex) => (
            <div className="variable-row" key={`${variable.symbol}-${variableIndex}`}>
              <span className={`variable-symbol variable-symbol--${variable.tone}`}><MathFormula>{variable.symbol}</MathFormula></span>
              <div><strong>{variable.name}</strong><small>{variable.value}</small></div>
            </div>
          ))}
        </section>
      </div>
    </aside>
  )
}

function Timeline({ current, total, playing, stage, onChange, onPlay, onPrev, onNext, onReset }: {
  current: number
  total: number
  playing: boolean
  stage: Step['stage']
  onChange: (value: number) => void
  onPlay: () => void
  onPrev: () => void
  onNext: () => void
  onReset: () => void
}) {
  const progress = total <= 1 ? 0 : (current / (total - 1)) * 100
  return (
    <footer className="timeline">
      <div className="transport">
        <button type="button" onClick={onReset} title="回到开头" aria-label="回到开头"><RotateCcw size={17} /></button>
        <button type="button" onClick={onPrev} disabled={current === 0} title="上一步" aria-label="上一步"><ChevronLeft size={19} /></button>
        <button type="button" onClick={onPlay} className="play-button" title={playing ? '暂停' : '播放'} aria-label={playing ? '暂停' : '播放'}>{playing ? <Pause size={18} /> : <Play size={18} fill="currentColor" />}</button>
        <button type="button" onClick={onNext} disabled={current === total - 1} title="下一步" aria-label="下一步"><ChevronRight size={19} /></button>
      </div>
      <div className="timeline-track">
        <div className="timeline-meta"><strong>{stage}</strong><span>{current + 1} / {total}</span></div>
        <div className="range-wrap" style={{ '--progress': `${progress}%` } as React.CSSProperties}>
          <input type="range" min="0" max={total - 1} value={current} onChange={(event) => onChange(Number(event.target.value))} aria-label="教学进度" />
        </div>
        <div className="stage-labels" aria-hidden="true"><span>输入</span><span>前向传播</span><span>损失</span><span>反向传播</span><span>更新</span></div>
      </div>
      <div className="shortcut-hint"><kbd>←</kbd><kbd>→</kbd><span>逐步查看</span></div>
    </footer>
  )
}

function Workbench({ initialTutorialId = 'logistic', onModeChange }: { initialTutorialId?: string; onModeChange: (tutorialId: string) => void }) {
  const initialTutorial = tutorials.find((tutorial) => tutorial.id === initialTutorialId) ?? tutorials[0]
  const [config, setConfig] = useState<Config>(() => copyConfig(initialTutorial.config))
  const [stepIndex, setStepIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const steps = useMemo(() => buildSteps(config), [config])
  const safeStepIndex = Math.min(stepIndex, steps.length - 1)
  const currentStep = steps[safeStepIndex]
  const input = inputDetails(config.dataMode)

  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => {
      setStepIndex((current) => {
        if (current >= steps.length - 1) {
          setPlaying(false)
          return current
        }
        return current + 1
      })
    }, 1550)
    return () => window.clearInterval(timer)
  }, [playing, steps.length])

  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return
      if (event.key === 'ArrowRight') setStepIndex((current) => Math.min(steps.length - 1, current + 1))
      if (event.key === 'ArrowLeft') setStepIndex((current) => Math.max(0, current - 1))
      if (event.key === ' ') {
        event.preventDefault()
        setPlaying((value) => !value)
      }
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  }, [steps.length])

  const changeConfig = (next: Config) => {
    setConfig(next)
    onModeChange('custom')
    setPlaying(false)
    setStepIndex(0)
  }

  return (
    <main className="app-shell">
      <SettingsPanel config={config} onChange={changeConfig} />

      <section className="workspace" aria-label="网络可视化">
        <div className="workspace-head">
          <div>
            <span className="workspace-kicker"><Sparkles size={14} /> {currentStep.stage}</span>
            <h2><StepHeading step={currentStep} /></h2>
            <p className="workspace-summary">{currentStep.subtitle}</p>
          </div>
          <div className="shape-readout">
            <span>数据形状</span><strong>{input.shape}</strong>
          </div>
        </div>
        <NetworkCanvas config={config} step={currentStep} />
        <NeuronFocus config={config} step={currentStep} />
      </section>

      <Inspector step={currentStep} index={safeStepIndex} total={steps.length} />

      <Timeline
        current={safeStepIndex}
        total={steps.length}
        playing={playing}
        stage={currentStep.stage}
        onChange={(value) => { setStepIndex(value); setPlaying(false) }}
        onPlay={() => {
          if (safeStepIndex === steps.length - 1) setStepIndex(0)
          setPlaying((value) => !value)
        }}
        onPrev={() => { setStepIndex((value) => Math.max(0, value - 1)); setPlaying(false) }}
        onNext={() => { setStepIndex((value) => Math.min(steps.length - 1, value + 1)); setPlaying(false) }}
        onReset={() => { setStepIndex(0); setPlaying(false) }}
      />
    </main>
  )
}

function parseInitialRoute() {
  const hash = window.location.hash.replace(/^#/, '')
  if (hash.startsWith('lab/')) return { view: 'lab' as const, tutorialId: hash.slice(4) }
  if (hash.startsWith('notes/')) return { view: 'notes' as const, chapterId: hash.slice(6) }
  return { view: 'notes' as const }
}

export default function App() {
  const initialRoute = useMemo(parseInitialRoute, [])
  const [view, setView] = useState<'notes' | 'lab'>(initialRoute.view)
  const [labTutorialId, setLabTutorialId] = useState(initialRoute.view === 'lab' ? initialRoute.tutorialId : 'logistic')
  const [notesSession, setNotesSession] = useState(0)
  const [labSession, setLabSession] = useState(0)

  const openNotes = () => {
    setNotesSession((value) => value + 1)
    setView('notes')
    window.history.replaceState(null, '', '#notes')
  }

  const openLab = (tutorialId = 'logistic') => {
    setLabTutorialId(tutorialId)
    setLabSession((value) => value + 1)
    setView('lab')
    window.history.replaceState(null, '', `#lab/${tutorialId}`)
  }

  return (
    <div className={`site-root site-root--${view}`}>
      <header className={`site-header site-header--${view}`}>
        <button type="button" className="site-brand" onClick={openNotes}>
          <span><Activity size={18} /></span>
          <div><strong>Deep Learning 学习站</strong><small>Notes + Neural Workbench</small></div>
        </button>
        <nav aria-label="站点导航">
          <button type="button" aria-label="课程笔记" className={view === 'notes' ? 'active' : ''} onClick={openNotes}><BookOpen size={15} /><span className="nav-label-full">课程笔记</span><span className="nav-label-short">笔记</span></button>
          <button type="button" className={view === 'lab' ? 'active' : ''} onClick={() => openLab(labTutorialId === 'custom' ? 'logistic' : labTutorialId)}><SlidersHorizontal size={15} /> 实验台</button>
          {view === 'lab' && (
            <div className="lab-preset-nav" aria-label="经典示例">
              <span>经典示例</span>
              {tutorials.map((tutorial) => (
                <button key={tutorial.id} type="button" aria-label={tutorial.name} className={labTutorialId === tutorial.id ? 'active' : ''} onClick={() => openLab(tutorial.id)} aria-pressed={labTutorialId === tutorial.id}>
                  <span className="nav-label-full">{tutorial.name}</span><span className="nav-label-short">{tutorial.mobileName}</span>
                </button>
              ))}
              {labTutorialId === 'custom' && <strong>自由探索</strong>}
            </div>
          )}
        </nav>
        <a href={courseVideoUrl} target="_blank" rel="noreferrer"><Play size={14} fill="currentColor" /> 吴恩达课程视频</a>
      </header>
      <div className="site-content">
        {view === 'notes'
          ? (
            <Suspense fallback={<div className="site-loading" aria-label="正在载入课程笔记"><span /><span /><span /></div>}>
              <StudySite key={notesSession} initialChapterId={notesSession === 0 && initialRoute.view === 'notes' ? initialRoute.chapterId : undefined} onOpenLab={openLab} />
            </Suspense>
          )
          : labTutorialId === 'training'
            ? (
              <Suspense fallback={<div className="site-loading" aria-label="正在载入训练演示"><span /><span /><span /></div>}>
                <TrainingDemo key={labSession} />
              </Suspense>
            )
            : <Workbench key={labSession} initialTutorialId={labTutorialId} onModeChange={setLabTutorialId} />}
      </div>
    </div>
  )
}
