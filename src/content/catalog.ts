export type NoteChapter = {
  id: string
  file: string
  title: string
  englishTitle?: string
  week?: string
  lab?: 'logistic' | 'neuron' | 'shallow' | 'deep'
}

export type NoteCourse = {
  id: string
  number: string
  title: string
  englishTitle: string
  description: string
  chapters: NoteChapter[]
}

export const courseVideoUrl = 'https://www.bilibili.com/video/BV16r4y1Y7jv'
export const officialCourseUrl = 'https://www.coursera.org/specializations/deep-learning'
export const notesSourceUrl = 'https://github.com/fengdu78/deeplearning_ai_books'

export const noteCourses: NoteCourse[] = [
  {
    id: 'course-1',
    number: '01',
    title: '神经网络和深度学习',
    englishTitle: 'Neural Networks and Deep Learning',
    description: '从二分类、逻辑回归到浅层与深层神经网络，建立整套前向和反向传播直觉。',
    chapters: [
      { id: 'lesson1-week1', file: 'lesson1-week1.md', week: '第 1 周', title: '深度学习引言', englishTitle: 'Introduction to Deep Learning' },
      { id: 'lesson1-week2', file: 'lesson1-week2.md', week: '第 2 周', title: '神经网络的编程基础', englishTitle: 'Basics of Neural Network Programming', lab: 'logistic' },
      { id: 'lesson1-week3', file: 'lesson1-week3.md', week: '第 3 周', title: '浅层神经网络', englishTitle: 'Shallow Neural Networks', lab: 'shallow' },
      { id: 'lesson1-week4', file: 'lesson1-week4.md', week: '第 4 周', title: '深层神经网络', englishTitle: 'Deep Neural Networks', lab: 'deep' },
    ],
  },
  {
    id: 'course-2',
    number: '02',
    title: '改善深层神经网络',
    englishTitle: 'Improving Deep Neural Networks',
    description: '学习正则化、优化算法、超参数调试、Batch Normalization 和深度学习框架。',
    chapters: [
      { id: 'lesson2-week1', file: 'lesson2-week1.md', week: '第 1 周', title: '深度学习的实践层面', englishTitle: 'Practical Aspects of Deep Learning' },
      { id: 'lesson2-week2', file: 'lesson2-week2.md', week: '第 2 周', title: '优化算法', englishTitle: 'Optimization Algorithms' },
      { id: 'lesson2-week3', file: 'lesson2-week3.md', week: '第 3 周', title: '超参数调试与 Batch Normalization', englishTitle: 'Hyperparameter Tuning and Batch Normalization' },
    ],
  },
  {
    id: 'course-3',
    number: '03',
    title: '结构化机器学习项目',
    englishTitle: 'Structuring Machine Learning Projects',
    description: '围绕误差分析、数据分布、迁移学习和端到端学习，建立系统性的 ML 决策方法。',
    chapters: [
      { id: 'lesson3-week1', file: 'lesson3-week1.md', week: '第 1 周', title: '机器学习策略（1）', englishTitle: 'ML Strategy (1)' },
      { id: 'lesson3-week2', file: 'lesson3-week2.md', week: '第 2 周', title: '机器学习策略（2）', englishTitle: 'ML Strategy (2)' },
    ],
  },
  {
    id: 'course-4',
    number: '04',
    title: '卷积神经网络',
    englishTitle: 'Convolutional Neural Networks',
    description: '从卷积基础扩展到经典网络、目标检测、人脸识别与神经风格迁移。',
    chapters: [
      { id: 'lesson4-week1', file: 'lesson4-week1.md', week: '第 1 周', title: '卷积神经网络基础', englishTitle: 'Foundations of CNNs' },
      { id: 'lesson4-week2', file: 'lesson4-week2.md', week: '第 2 周', title: '深度卷积网络实例探究', englishTitle: 'Deep Convolutional Models' },
      { id: 'lesson4-week3', file: 'lesson4-week3.md', week: '第 3 周', title: '目标检测', englishTitle: 'Object Detection' },
      { id: 'lesson4-week4', file: 'lesson4-week4.md', week: '第 4 周', title: '人脸识别与神经风格迁移', englishTitle: 'Face Recognition and Neural Style Transfer' },
    ],
  },
  {
    id: 'course-5',
    number: '05',
    title: '序列模型',
    englishTitle: 'Sequence Models',
    description: '学习 RNN、GRU、LSTM、词嵌入、序列生成、集束搜索和注意力机制。',
    chapters: [
      { id: 'lesson5-week1', file: 'lesson5-week1.md', week: '第 1 周', title: '循环序列模型', englishTitle: 'Recurrent Neural Networks' },
      { id: 'lesson5-week2', file: 'lesson5-week2.md', week: '第 2 周', title: '自然语言处理与词嵌入', englishTitle: 'NLP and Word Embeddings' },
      { id: 'lesson5-week3', file: 'lesson5-week3.md', week: '第 3 周', title: '序列模型与注意力机制', englishTitle: 'Sequence Models and Attention' },
    ],
  },
]

export const supplementaryNotes: NoteChapter[] = [
  { id: 'notation', file: 'notation.md', title: '深度学习符号表', englishTitle: 'Notation Guide' },
  { id: 'math', file: 'math.md', title: '机器学习数学基础', englishTitle: 'Mathematics for Machine Learning' },
  { id: 'interview', file: 'interview.md', title: '吴恩达访谈实录', englishTitle: 'AI Pioneer Interviews' },
]

export const allNoteChapters = [...noteCourses.flatMap((course) => course.chapters), ...supplementaryNotes]

export function findNoteChapter(id: string) {
  return allNoteChapters.find((chapter) => chapter.id === id)
}

export function findCourseForChapter(id: string) {
  return noteCourses.find((course) => course.chapters.some((chapter) => chapter.id === id))
}
