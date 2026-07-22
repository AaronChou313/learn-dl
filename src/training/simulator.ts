export type DatasetSplit = 'train' | 'validation' | 'test'

export type DataPoint = {
  x: number
  y: number
  label: 0 | 1
  split: DatasetSplit
}

export type NetworkState = {
  weights: number[][][]
  biases: number[][]
}

export type TrainingSnapshot = {
  epoch: number
  state: NetworkState
  trainLoss: number
  validationLoss: number
  testLoss: number
  trainAccuracy: number
  validationAccuracy: number
  testAccuracy: number
}

export type ModelSpec = {
  id: 'single' | 'shallow' | 'deep'
  name: string
  shortName: string
  layers: number[]
  learningRate: number
  description: string
}

export type TrainingRun = {
  spec: ModelSpec
  snapshots: TrainingSnapshot[]
  bestEpoch: number
  bestSnapshot: TrainingSnapshot
}

export const MODEL_SPECS: ModelSpec[] = [
  {
    id: 'single',
    name: '单个神经元',
    shortName: '单神经元',
    layers: [2, 1],
    learningRate: 0.18,
    description: '只能学习一条线性决策边界',
  },
  {
    id: 'shallow',
    name: '浅层网络',
    shortName: '浅层',
    layers: [2, 4, 1],
    learningRate: 0.22,
    description: '一个隐藏层可以组合弯曲边界',
  },
  {
    id: 'deep',
    name: '深层网络',
    shortName: '深层',
    layers: [2, 6, 4, 1],
    learningRate: 0.18,
    description: '多层逐步组合更复杂的特征',
  },
]

function seededRandom(seed: number) {
  let value = seed >>> 0
  return () => {
    value += 0x6D2B79F5
    let next = value
    next = Math.imul(next ^ (next >>> 15), next | 1)
    next ^= next + Math.imul(next ^ (next >>> 7), next | 61)
    return ((next ^ (next >>> 14)) >>> 0) / 4294967296
  }
}

function normalNoise(random: () => number) {
  const u = Math.max(random(), Number.EPSILON)
  const v = Math.max(random(), Number.EPSILON)
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

export function createTwoMoonsDataset(seed = 19): DataPoint[] {
  const random = seededRandom(seed)
  const perClass = 60
  const groups: Array<Omit<DataPoint, 'split'>[]> = [[], []]

  for (let label = 0; label <= 1; label += 1) {
    for (let index = 0; index < perClass; index += 1) {
      const angle = Math.PI * (index / (perClass - 1))
      const noiseX = normalNoise(random) * 0.055
      const noiseY = normalNoise(random) * 0.055
      const point = label === 0
        ? { x: Math.cos(angle) + noiseX, y: Math.sin(angle) + noiseY, label: 0 as const }
        : { x: 1 - Math.cos(angle) + noiseX, y: 0.42 - Math.sin(angle) + noiseY, label: 1 as const }
      groups[label].push(point)
    }
  }

  return groups.flatMap((group) => {
    const shuffled = [...group]
    for (let index = shuffled.length - 1; index > 0; index -= 1) {
      const swapIndex = Math.floor(random() * (index + 1))
      ;[shuffled[index], shuffled[swapIndex]] = [shuffled[swapIndex], shuffled[index]]
    }
    return shuffled.map((point, index) => ({
      ...point,
      split: index < 42 ? 'train' as const : index < 51 ? 'validation' as const : 'test' as const,
    }))
  })
}

function cloneState(state: NetworkState): NetworkState {
  return {
    weights: state.weights.map((layer) => layer.map((row) => [...row])),
    biases: state.biases.map((layer) => [...layer]),
  }
}

function initializeState(layers: number[], seed: number): NetworkState {
  const random = seededRandom(seed)
  const weights: number[][][] = []
  const biases: number[][] = []

  for (let layer = 1; layer < layers.length; layer += 1) {
    const inputCount = layers[layer - 1]
    const outputCount = layers[layer]
    const limit = Math.sqrt(6 / (inputCount + outputCount))
    weights.push(Array.from({ length: outputCount }, () => (
      Array.from({ length: inputCount }, () => (random() * 2 - 1) * limit)
    )))
    biases.push(Array.from({ length: outputCount }, () => 0))
  }
  return { weights, biases }
}

function sigmoid(value: number) {
  if (value >= 0) return 1 / (1 + Math.exp(-value))
  const exponential = Math.exp(value)
  return exponential / (1 + exponential)
}

function forward(state: NetworkState, point: Pick<DataPoint, 'x' | 'y'>) {
  const activations: number[][] = [[point.x, point.y]]
  const linearValues: number[][] = []

  state.weights.forEach((weights, layerIndex) => {
    const previous = activations[layerIndex]
    const z = weights.map((row, neuronIndex) => (
      row.reduce((sum, weight, inputIndex) => sum + weight * previous[inputIndex], state.biases[layerIndex][neuronIndex])
    ))
    const isOutput = layerIndex === state.weights.length - 1
    const a = z.map((value) => isOutput ? sigmoid(value) : Math.tanh(value))
    linearValues.push(z)
    activations.push(a)
  })

  return { activations, linearValues, prediction: activations.at(-1)?.[0] ?? 0 }
}

function evaluate(state: NetworkState, points: DataPoint[]) {
  if (!points.length) return { loss: 0, accuracy: 0 }
  let loss = 0
  let correct = 0
  points.forEach((point) => {
    const prediction = Math.min(1 - 1e-7, Math.max(1e-7, forward(state, point).prediction))
    loss += -(point.label * Math.log(prediction) + (1 - point.label) * Math.log(1 - prediction))
    if ((prediction >= 0.5 ? 1 : 0) === point.label) correct += 1
  })
  return { loss: loss / points.length, accuracy: correct / points.length }
}

function trainEpoch(state: NetworkState, points: DataPoint[], learningRate: number) {
  const gradientWeights = state.weights.map((layer) => layer.map((row) => row.map(() => 0)))
  const gradientBiases = state.biases.map((layer) => layer.map(() => 0))

  points.forEach((point) => {
    const { activations } = forward(state, point)
    let delta = [(activations.at(-1)?.[0] ?? 0) - point.label]

    for (let layerIndex = state.weights.length - 1; layerIndex >= 0; layerIndex -= 1) {
      const previous = activations[layerIndex]
      delta.forEach((value, neuronIndex) => {
        gradientBiases[layerIndex][neuronIndex] += value
        previous.forEach((activation, inputIndex) => {
          gradientWeights[layerIndex][neuronIndex][inputIndex] += value * activation
        })
      })

      if (layerIndex > 0) {
        const previousLayerActivation = activations[layerIndex]
        delta = previousLayerActivation.map((activation, inputIndex) => {
          const propagated = delta.reduce((sum, value, neuronIndex) => (
            sum + state.weights[layerIndex][neuronIndex][inputIndex] * value
          ), 0)
          return propagated * (1 - activation * activation)
        })
      }
    }
  })

  const scale = learningRate / points.length
  state.weights.forEach((layer, layerIndex) => {
    layer.forEach((row, neuronIndex) => {
      row.forEach((_, inputIndex) => {
        state.weights[layerIndex][neuronIndex][inputIndex] -= scale * gradientWeights[layerIndex][neuronIndex][inputIndex]
      })
      state.biases[layerIndex][neuronIndex] -= scale * gradientBiases[layerIndex][neuronIndex]
    })
  })
}

function createSnapshot(epoch: number, state: NetworkState, dataset: DataPoint[]): TrainingSnapshot {
  const train = evaluate(state, dataset.filter((point) => point.split === 'train'))
  const validation = evaluate(state, dataset.filter((point) => point.split === 'validation'))
  const test = evaluate(state, dataset.filter((point) => point.split === 'test'))
  return {
    epoch,
    state: cloneState(state),
    trainLoss: train.loss,
    validationLoss: validation.loss,
    testLoss: test.loss,
    trainAccuracy: train.accuracy,
    validationAccuracy: validation.accuracy,
    testAccuracy: test.accuracy,
  }
}

export function createTrainingRun(spec: ModelSpec, dataset: DataPoint[], epochs: number): TrainingRun {
  const trainPoints = dataset.filter((point) => point.split === 'train')
  const seed = spec.id === 'single' ? 101 : spec.id === 'shallow' ? 211 : 307
  const state = initializeState(spec.layers, seed)
  const snapshots = [createSnapshot(0, state, dataset)]

  for (let epoch = 1; epoch <= epochs; epoch += 1) {
    trainEpoch(state, trainPoints, spec.learningRate)
    snapshots.push(createSnapshot(epoch, state, dataset))
  }

  const bestSnapshot = snapshots.slice(1).reduce((best, snapshot) => (
    snapshot.validationLoss < best.validationLoss ? snapshot : best
  ), snapshots[1])

  return { spec, snapshots, bestEpoch: bestSnapshot.epoch, bestSnapshot }
}

export function predict(state: NetworkState, x: number, y: number) {
  return forward(state, { x, y }).prediction
}

