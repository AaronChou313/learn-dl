import { useEffect, useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import rehypeRaw from 'rehype-raw'
import {
  ArrowLeft,
  ArrowRight,
  BookMarked,
  BookOpen,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  FlaskConical,
  GitFork,
  LibraryBig,
  ListTree,
  Menu,
  PlayCircle,
  Search,
  X,
} from 'lucide-react'
import {
  allNoteChapters,
  courseVideoUrl,
  findCourseForChapter,
  findNoteChapter,
  noteCourses,
  notesSourceUrl,
  officialCourseUrl,
  supplementaryNotes,
  type NoteChapter,
} from '../content/catalog'

type StudySiteProps = {
  initialChapterId?: string
  onOpenLab: (tutorialId?: string) => void
}

type Heading = { id: string; text: string; level: number }

const noteModules = import.meta.glob('../content/notes/*.md', { query: '?raw', import: 'default' }) as Record<string, () => Promise<string>>

function slugify(text: string) {
  const slug = text
    .toLowerCase()
    .replace(/<[^>]+>/g, '')
    .replace(/[^一-龥a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
  return slug || 'section'
}

function normalizeMarkdown(source: string) {
  const notesAssetsBase = `${import.meta.env.BASE_URL}notes-assets/`
  const withoutDocumentTitle = source.includes('[TOC]')
    ? source.replace(/^[\s\S]*?^\[TOC\][^\S\r\n]*(?:\r?\n)*/m, '')
    : source.replace(/^\s*#\s+[^\n]+(?:\r?\n)+/, '')

  return withoutDocumentTitle
    .replace(/\u200b/g, '')
    .replace(/^#([^#\s])/gm, '# $1')
    .replace(/\*\*([^*\n]+?)([：:])\*\*/g, '**$1**$2')
    .replace(/\]\(notation\.html\)/g, '](#notes/notation)')
    .replace(/(?:\.\.\/)?images\//g, notesAssetsBase)
}

function extractHeadings(source: string) {
  const headings: Heading[] = []
  const slugCounts = new Map<string, number>()
  for (const match of source.matchAll(/^(#{2,3})\s+(.+)$/gm)) {
    const text = match[2].replace(/[*_`]/g, '').trim()
    const baseSlug = slugify(text)
    const count = slugCounts.get(baseSlug) ?? 0
    slugCounts.set(baseSlug, count + 1)
    headings.push({ id: count ? `${baseSlug}-${count + 1}` : baseSlug, text, level: match[1].length })
  }
  return headings
}

function SourceNotice({ compact = false }: { compact?: boolean }) {
  return (
    <aside className={compact ? 'source-notice source-notice--compact' : 'source-notice'}>
      <BookMarked size={18} />
      <div>
        <strong>转载笔记 · 请保留来源署名</strong>
        <p>内容整理自黄海广博士等贡献者维护的 <code>fengdu78/deeplearning_ai_books</code>，免费传播、非商业使用。</p>
        <a href={notesSourceUrl} target="_blank" rel="noreferrer">查看原始仓库 <ExternalLink size={13} /></a>
      </div>
    </aside>
  )
}

function CourseSidebar({ activeId, onSelect, open, onClose }: { activeId?: string; onSelect: (chapter: NoteChapter) => void; open: boolean; onClose: () => void }) {
  const activeCourse = activeId ? findCourseForChapter(activeId)?.id : undefined
  const [expanded, setExpanded] = useState<Record<string, boolean>>(() => Object.fromEntries(noteCourses.map((course) => [course.id, course.id === (activeCourse ?? 'course-1')])))

  useEffect(() => {
    if (!activeCourse) return
    setExpanded((current) => ({ ...current, [activeCourse]: true }))
  }, [activeCourse])

  return (
    <aside className={`course-sidebar ${open ? 'course-sidebar--open' : ''}`} aria-label="课程目录">
      <div className="course-sidebar-head">
        <div><LibraryBig size={17} /><strong>课程目录</strong></div>
        <button type="button" onClick={onClose} aria-label="关闭课程目录"><X size={18} /></button>
      </div>
      <nav>
        {noteCourses.map((course) => (
          <section className="course-group" key={course.id}>
            <button type="button" className="course-group-toggle" onClick={() => setExpanded((current) => ({ ...current, [course.id]: !current[course.id] }))} aria-expanded={expanded[course.id]}>
              <span>{course.number}</span>
              <strong>{course.title}</strong>
              <ChevronDown size={14} />
            </button>
            {expanded[course.id] && (
              <div className="course-chapters">
                {course.chapters.map((chapter) => (
                  <button key={chapter.id} type="button" className={activeId === chapter.id ? 'active' : ''} onClick={() => { onSelect(chapter); onClose() }}>
                    <span>{chapter.week}</span>
                    <strong>{chapter.title}</strong>
                    {chapter.lab && <FlaskConical size={12} />}
                  </button>
                ))}
              </div>
            )}
          </section>
        ))}
        <section className="course-group course-group--supplementary">
          <div className="course-group-label"><span>+</span><strong>补充资料</strong></div>
          <div className="course-chapters">
            {supplementaryNotes.map((chapter) => (
              <button key={chapter.id} type="button" className={activeId === chapter.id ? 'active' : ''} onClick={() => { onSelect(chapter); onClose() }}>
                <span>附录</span><strong>{chapter.title}</strong>
              </button>
            ))}
          </div>
        </section>
      </nav>
    </aside>
  )
}

function NotesHome({ onSelect, onOpenLab }: { onSelect: (chapter: NoteChapter) => void; onOpenLab: (tutorialId?: string) => void }) {
  const [query, setQuery] = useState('')
  const matches = useMemo(() => {
    const keyword = query.trim().toLowerCase()
    if (!keyword) return []
    return allNoteChapters.filter((chapter) => `${chapter.title} ${chapter.englishTitle ?? ''}`.toLowerCase().includes(keyword))
  }, [query])

  return (
    <div className="notes-home">
      <section className="notes-intro">
        <div className="notes-intro-copy">
          <span className="notes-intro-mark"><BookOpen size={19} /> Deep Learning 学习路径</span>
          <h1>先读懂概念，再亲手看它运转。</h1>
          <p>完整收录吴恩达 Deep Learning Specialization 中文笔记，并将逻辑回归、神经元、浅层网络和深层网络连接到可逐步控制的实验台。</p>
          <div className="notes-intro-actions">
            <button type="button" onClick={() => onSelect(noteCourses[0].chapters[0])}><BookOpen size={16} /> 从第一课开始</button>
            <button type="button" className="secondary" onClick={() => onOpenLab('logistic')}><FlaskConical size={16} /> 打开实验台</button>
            <a href={courseVideoUrl} target="_blank" rel="noreferrer"><PlayCircle size={16} /> 观看课程视频</a>
          </div>
        </div>
        <div className="learning-loop" aria-label="学习循环">
          <div><span>1</span><strong>阅读笔记</strong><small>建立概念和符号</small></div>
          <ChevronRight size={17} />
          <div><span>2</span><strong>观看视频</strong><small>听完整课程讲解</small></div>
          <ChevronRight size={17} />
          <div><span>3</span><strong>动手实验</strong><small>逐步验证计算过程</small></div>
        </div>
      </section>

      <SourceNotice />

      <section className="course-overview">
        <div className="course-overview-head">
          <div><h2>五门课程，一条完整学习路径</h2><p>16 个周章节 · 数学基础 · 符号表 · 访谈实录</p></div>
          <label className="notes-search"><Search size={15} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="搜索章节，例如：卷积、优化、注意力" /></label>
        </div>
        {query && (
          <div className="search-results">
            {matches.length ? matches.map((chapter) => (
              <button type="button" key={chapter.id} onClick={() => onSelect(chapter)}><Search size={14} /><span><strong>{chapter.title}</strong><small>{chapter.englishTitle}</small></span><ArrowRight size={14} /></button>
            )) : <p>没有匹配的章节。可以尝试课程名或主题关键词。</p>}
          </div>
        )}
        <div className="course-list">
          {noteCourses.map((course) => (
            <article className="course-row" key={course.id}>
              <div className="course-number">{course.number}</div>
              <div className="course-summary"><h3>{course.title}</h3><span>{course.englishTitle}</span><p>{course.description}</p></div>
              <div className="course-week-list">
                {course.chapters.map((chapter) => (
                  <button type="button" key={chapter.id} onClick={() => onSelect(chapter)}>
                    <span>{chapter.week}</span><strong>{chapter.title}</strong>{chapter.lab ? <FlaskConical size={13} /> : <ArrowRight size={13} />}
                  </button>
                ))}
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="notes-resources">
        <a href={officialCourseUrl} target="_blank" rel="noreferrer"><BookOpen size={18} /><span><strong>Deep Learning Specialization</strong><small>Coursera 官方课程页面</small></span><ExternalLink size={15} /></a>
        <a href={courseVideoUrl} target="_blank" rel="noreferrer"><PlayCircle size={18} /><span><strong>吴恩达课程视频</strong><small>Bilibili 视频合集</small></span><ExternalLink size={15} /></a>
        <a href={notesSourceUrl} target="_blank" rel="noreferrer"><GitFork size={18} /><span><strong>转载笔记原仓库</strong><small>fengdu78/deeplearning_ai_books</small></span><ExternalLink size={15} /></a>
      </section>
    </div>
  )
}

function NoteReader({ chapter, onSelect, onOpenHome, onOpenLab, onOpenMenu }: { chapter: NoteChapter; onSelect: (chapter: NoteChapter) => void; onOpenHome: () => void; onOpenLab: (tutorialId?: string) => void; onOpenMenu: () => void }) {
  const [content, setContent] = useState('')
  const [loadState, setLoadState] = useState<'loading' | 'ready' | 'error'>('loading')
  const course = findCourseForChapter(chapter.id)
  const index = allNoteChapters.findIndex((item) => item.id === chapter.id)
  const previous = index > 0 ? allNoteChapters[index - 1] : undefined
  const next = index < allNoteChapters.length - 1 ? allNoteChapters[index + 1] : undefined
  const normalized = useMemo(() => normalizeMarkdown(content), [content])
  const headings = useMemo(() => extractHeadings(normalized), [normalized])
  let headingIndex = 0

  useEffect(() => {
    let cancelled = false
    setLoadState('loading')
    setContent('')
    const key = `../content/notes/${chapter.file}`
    const loader = noteModules[key]

    if (!loader) {
      setLoadState('error')
      return () => { cancelled = true }
    }

    loader()
      .then((source) => {
        if (cancelled) return
        setContent(source)
        setLoadState('ready')
        document.querySelector('.note-reader-shell')?.scrollTo({ top: 0, behavior: 'instant' })
      })
      .catch(() => {
        if (!cancelled) setLoadState('error')
      })
    return () => { cancelled = true }
  }, [chapter.file])

  const markdownComponents = {
    h1: ({ children }: React.HTMLAttributes<HTMLHeadingElement>) => <h1>{children}</h1>,
    h2: ({ children }: React.HTMLAttributes<HTMLHeadingElement>) => {
      const heading = headings[headingIndex++]
      return <h2 id={heading?.id}>{children}</h2>
    },
    h3: ({ children }: React.HTMLAttributes<HTMLHeadingElement>) => {
      const heading = headings[headingIndex++]
      return <h3 id={heading?.id}>{children}</h3>
    },
    img: ({ src, alt }: React.ImgHTMLAttributes<HTMLImageElement>) => <img src={src} alt={alt || '课程笔记配图'} loading="lazy" />,
    a: ({ href, children }: React.AnchorHTMLAttributes<HTMLAnchorElement>) => href?.startsWith('/notes/')
      ? <button type="button" className="inline-note-link" onClick={() => { const target = findNoteChapter(href.replace('/notes/', '')); if (target) onSelect(target) }}>{children}</button>
      : <a href={href} target={href?.startsWith('http') ? '_blank' : undefined} rel="noreferrer">{children}</a>,
  }

  return (
    <div className="note-reader-shell">
      <main className="note-reader">
        <div className="reader-mobile-bar"><button type="button" onClick={onOpenMenu}><Menu size={17} /> 课程目录</button><span>{chapter.week ?? '补充资料'}</span></div>
        <header className="note-reader-header">
          <div className="note-breadcrumb"><button type="button" onClick={onOpenHome}>课程笔记</button><ChevronRight size={12} />{course && <><span>{course.title}</span><ChevronRight size={12} /></>}<strong>{chapter.week ?? '补充资料'}</strong></div>
          <h1>{chapter.title}</h1>
          {chapter.englishTitle && <p>{chapter.englishTitle}</p>}
          <div className="reader-actions">
            <a href={courseVideoUrl} target="_blank" rel="noreferrer"><PlayCircle size={15} /> 观看课程视频</a>
            {chapter.lab && <button type="button" onClick={() => onOpenLab(chapter.lab)}><FlaskConical size={15} /> 在实验台练习</button>}
            <a href={notesSourceUrl} target="_blank" rel="noreferrer"><GitFork size={15} /> 查看笔记来源</a>
          </div>
        </header>

        {loadState === 'loading' ? (
          <div className="reader-loading"><span /><span /><span /><span /></div>
        ) : loadState === 'error' ? (
          <div className="reader-error" role="alert">
            <strong>这篇笔记暂时无法载入</strong>
            <p>请刷新页面重试，或通过页面上的“查看笔记来源”前往原始仓库阅读。</p>
          </div>
        ) : (
          <article className="markdown-body">
            <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeRaw, [rehypeKatex, { strict: false }]]} components={markdownComponents}>{normalized}</ReactMarkdown>
          </article>
        )}

        <SourceNotice compact />
        <nav className="reader-pagination">
          {previous ? <button type="button" onClick={() => onSelect(previous)}><ArrowLeft size={15} /><span><small>上一章</small><strong>{previous.title}</strong></span></button> : <span />}
          {next && <button type="button" onClick={() => onSelect(next)}><span><small>下一章</small><strong>{next.title}</strong></span><ArrowRight size={15} /></button>}
        </nav>
      </main>

      <aside className="page-outline" aria-label="本章目录">
        <div><ListTree size={15} /><strong>本章目录</strong></div>
        <nav>
          {headings.slice(0, 24).map((heading) => (
            <button key={heading.id} type="button" className={heading.level === 3 ? 'nested' : ''} onClick={() => document.getElementById(heading.id)?.scrollIntoView({ behavior: 'smooth' })}>
              {heading.text}
            </button>
          ))}
        </nav>
        {headings.length > 24 && <small>本章目录较长，正文中继续按小节展开。</small>}
      </aside>
    </div>
  )
}

export default function StudySite({ initialChapterId, onOpenLab }: StudySiteProps) {
  const [chapter, setChapter] = useState<NoteChapter | undefined>(() => initialChapterId ? findNoteChapter(initialChapterId) : undefined)
  const [sidebarOpen, setSidebarOpen] = useState(false)

  const selectChapter = (next: NoteChapter) => {
    setChapter(next)
    window.history.replaceState(null, '', `#notes/${next.id}`)
  }

  const openHome = () => {
    setChapter(undefined)
    setSidebarOpen(false)
    window.history.replaceState(null, '', '#notes')
  }

  return (
    <div className="study-layout">
      <CourseSidebar activeId={chapter?.id} onSelect={selectChapter} open={sidebarOpen} onClose={() => setSidebarOpen(false)} />
      {chapter
        ? <NoteReader chapter={chapter} onSelect={selectChapter} onOpenHome={openHome} onOpenLab={onOpenLab} onOpenMenu={() => setSidebarOpen(true)} />
        : <NotesHome onSelect={selectChapter} onOpenLab={onOpenLab} />}
      {sidebarOpen && <button type="button" className="sidebar-backdrop" aria-label="关闭课程目录" onClick={() => setSidebarOpen(false)} />}
    </div>
  )
}
