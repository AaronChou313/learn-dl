# Deep Learning 学习站

一个面向中文深度学习初学者的“课程笔记 + 神经网络实验台”学习网站。项目将吴恩达 Deep Learning Specialization 中文课程笔记与可逐步控制的神经网络可视化结合起来，让概念、公式和计算过程能够相互对应。

## 在线预览

[打开 Deep Learning 学习站](https://aaronchou313.github.io/learn-dl/)

## 主要功能

### 课程笔记

- 五门 Deep Learning Specialization 课程，共 16 个周章节
- 深度学习符号表、机器学习数学基础和吴恩达访谈实录
- 支持 GFM、数学公式、表格、代码和课程配图
- 提供课程目录、本章目录、搜索、上一章和下一章导航
- 每个阅读页均提供课程视频、原始笔记仓库和相关实验入口
- 桌面端使用课程侧栏与本章目录，移动端使用可展开的课程抽屉

### 神经网络实验台

- 从逻辑回归和单个神经元逐步扩展到浅层、深层神经网络
- 自定义网络层数、每层神经元数量、激活函数、损失函数和学习率
- 在标量、向量和矩阵三种数据形状之间切换
- 每个神经元展示 `w`、`b`、`z`、`a`，并聚焦当前参与计算的神经元
- 逐步展示前向传播、损失计算、反向传播和参数更新
- 使用 KaTeX 展示通用公式、数值代入和变量字典
- 支持播放、暂停、上一步、下一步、重置和进度条跳转

## 学习路径

课程笔记中的相关章节可以直接打开对应实验预设：

| 学习阶段 | 笔记入口 | 实验预设 |
| --- | --- | --- |
| 逻辑回归 | 第一课第 2 周 | 标量输入、Sigmoid、BCE |
| 单个神经元 | 实验台教程 | 向量输入、单神经元、MSE |
| 浅层神经网络 | 第一课第 3 周 | `3 -> 1`、Tanh / Sigmoid |
| 深层神经网络 | 第一课第 4 周 | `4 -> 3 -> 2 -> 1`、批量矩阵输入 |

实验过程按照以下顺序展开：

1. 将输入定义为第 0 层激活值：`A[0] = X`
2. 初始化每层权重 `W[l]` 和偏置 `b[l]`
3. 逐层计算线性映射：`Z[l] = W[l]A[l-1] + b[l]`
4. 逐层计算非线性激活：`A[l] = g(Z[l])`
5. 将最后一层激活值作为预测 `y_hat`
6. 计算预测与真实标签之间的损失
7. 从 `dA[L]` 开始反向传播
8. 每层计算 `dZ[l]`、`dW[l]`、`db[l]` 和 `dA[l-1]`
9. 使用学习率更新该层的 `W[l]` 与 `b[l]`

## 笔记来源与授权说明

本站课程笔记转载并重新编排自公开分享项目 [fengdu78/deeplearning_ai_books](https://github.com/fengdu78/deeplearning_ai_books)，主要由黄海广博士及原项目贡献者整理，内容对应吴恩达老师的 Deep Learning Specialization。

原项目 README 声明笔记可以免费传播、不得用于商业用途，转载时须注明原始仓库。本站未将转载内容声明为原创，并在笔记首页和每个阅读页持续展示来源。

- [转载笔记原仓库](https://github.com/fengdu78/deeplearning_ai_books)
- [吴恩达课程视频（Bilibili）](https://www.bilibili.com/video/BV16r4y1Y7jv)
- [Deep Learning Specialization（Coursera）](https://www.coursera.org/specializations/deep-learning)
- 详细说明见 [NOTICE-NOTES.md](./NOTICE-NOTES.md)

## 仓库授权

本仓库采用混合授权，不能将整个仓库笼统理解为 MIT：

- 本项目自行编写的程序代码、样式、配置和原创文档使用 [MIT License](./LICENSE-CODE)。
- `src/content/notes/` 与 `public/notes-assets/` 不适用 MIT，仅遵循上游 README 声明的“禁止商用、自由传播、保留署名”条件。
- 根目录 [LICENSE](./LICENSE) 用于说明授权边界；[NOTICE-NOTES.md](./NOTICE-NOTES.md) 保留转载来源和上游原始声明。

因此，本项目代码是开源软件，但包含的转载教程笔记不是 OSI 定义下的开源内容。若要将网站用于商业场景，应先移除这些转载笔记与配图，或另行取得原权利人的明确许可。

## 内容存储约定

为避免把上游仓库的 HTML 导出、重复图片和编辑器文件带入网站，项目只保留实际参与构建的内容：

```text
src/content/notes/     # 19 篇 Markdown 笔记正文
public/notes-assets/   # 正文实际引用的 900 张配图
src/content/catalog.ts # 课程、章节、视频和实验关联信息
```

原始转载目录不作为项目运行时依赖。新增或更新笔记时，应同步检查图片引用，保证 `public/notes-assets/` 中没有缺失或未使用资源。

## 快速开始

环境要求：Node.js 20.19 或更高版本。

```bash
npm install
npm run dev
```

打开终端中 Vite 输出的本地地址，通常为 `http://127.0.0.1:5173/`。

## 常用命令

```bash
npm run dev      # 启动开发服务器
npm run build    # 类型检查并生成生产构建
npm run preview  # 本地预览生产构建
```

## 部署

推送到 `main` 分支后，GitHub Actions 会自动构建站点并发布到 GitHub Pages。部署工作流位于 `.github/workflows/deploy-pages.yml`。

## 页面路由

项目使用轻量 Hash 路由：

- `#notes`：课程笔记首页
- `#notes/<chapter-id>`：指定笔记章节
- `#lab/<tutorial-id>`：指定实验预设

## 技术栈

- React + TypeScript + Vite
- React Markdown、Remark GFM、Remark Math
- Rehype KaTeX、Rehype Raw
- KaTeX
- Lucide React
- CSS Grid、Flexbox 和 SVG 网络可视化

## 项目结构

```text
.
├── public/
│   └── notes-assets/          # 转载笔记实际使用的配图
├── src/
│   ├── components/
│   │   └── StudySite.tsx      # 笔记首页、阅读器和课程导航
│   ├── content/
│   │   ├── notes/             # 转载笔记 Markdown 正文
│   │   └── catalog.ts         # 课程元数据与实验关联
│   ├── App.tsx                # 站点外壳与神经网络实验台
│   ├── main.tsx               # 应用入口
│   ├── study-site.css         # 笔记站布局与响应式样式
│   └── styles.css             # 实验台设计令牌、布局和动画
├── NOTICE-NOTES.md            # 转载来源与使用说明
├── PRODUCT.md                 # 产品定位与设计原则
└── DESIGN.md                  # 视觉系统与交互规范
```

## 当前边界

实验台使用固定、易于复算的示例数值，目标是解释计算顺序和维度变化，并非通用神经网络训练引擎。转载笔记尽量保留上游内容，只针对网站渲染修正路径、标题和少量不兼容的公式标记。
