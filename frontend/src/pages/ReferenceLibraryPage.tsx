// frontend/src/pages/ReferenceLibraryPage.tsx
import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  CheckCircle2,
  Eye,
  FileImage,
  Filter,
  FolderOpen,
  Image as ImageIcon,
  Info,
  Loader2,
  Plus,
  Search,
  Shirt,
  Tag,
  Trash2,
  Upload,
  User,
  Users,
  X,
} from 'lucide-react'
import {
  deleteReferenceImage,
  fetchMatch,
  fetchReferenceCategories,
  fetchReferenceImages,
  uploadReferenceImage,
} from '../services/api'
import { useMatchStore } from '../store/useMatchStore'
import { ConfirmModal } from '../components/ui/ConfirmModal'
import { cn, formatIsoTimestamp } from '../lib/utils'
import type { Match, ReferenceImage } from '../types'

interface PendingFilePreview {
  id: string
  file: File
  previewUrl: string
  valid: boolean
  error?: string
}

const KIT_AND_TEAM_CATEGORIES = [
  'Team group photographs',
  'Jersey front photographs',
  'Jersey back photographs',
  'Shorts and kit photographs',
  'Training bib references',
]

const PLAYER_AND_OTHER_CATEGORIES = [
  'Individual player photographs',
  'Face close-ups',
  'Other match references',
]

const ALL_FALLBACK_CATEGORIES = [...KIT_AND_TEAM_CATEGORIES, ...PLAYER_AND_OTHER_CATEGORIES]
const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp'])
const MAX_FILE_BYTES = 20 * 1024 * 1024

export const ReferenceLibraryPage: React.FC = () => {
  const { matchId: routeMatchId } = useParams<{ matchId: string }>()
  const { activeMatchId, setActiveMatch } = useMatchStore()
  const matchId = routeMatchId || activeMatchId

  const [match, setMatch] = useState<Match | null>(null)
  const [images, setImages] = useState<ReferenceImage[]>([])
  const [categories, setCategories] = useState<string[]>(ALL_FALLBACK_CATEGORIES)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [selectedCategory, setSelectedCategory] = useState<string>('All')
  const [selectedTeam, setSelectedTeam] = useState<string>('All')
  const [searchQuery, setSearchQuery] = useState('')
  const [isDragging, setIsDragging] = useState(false)

  // Upload queue & metadata form
  const [uploadModalOpen, setUploadModalOpen] = useState(false)
  const [pendingFiles, setPendingFiles] = useState<PendingFilePreview[]>([])
  const [uploadTeam, setUploadTeam] = useState('Team A')
  const [uploadCategory, setUploadCategory] = useState('Team group photographs')
  const [uploadPlayerName, setUploadPlayerName] = useState('')
  const [uploadJerseyNumber, setUploadJerseyNumber] = useState('')
  const [uploadDescription, setUploadDescription] = useState('')
  const [uploadTags, setUploadTags] = useState('')
  const [isUploading, setIsUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState<{ done: number; total: number } | null>(null)
  const [uploadNotice, setUploadNotice] = useState<string | null>(null)

  // Preview lightbox & delete confirmation
  const [previewImage, setPreviewImage] = useState<ReferenceImage | null>(null)
  const [deleteTarget, setDeleteTarget] = useState<ReferenceImage | null>(null)
  const [deleting, setDeleting] = useState(false)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const pendingUrlsRef = useRef<string[]>([])

  // Keep track of object URLs so we revoke them reliably on clear/unmount
  useEffect(() => {
    return () => {
      pendingUrlsRef.current.forEach((url) => URL.revokeObjectURL(url))
      pendingUrlsRef.current = []
    }
  }, [])

  const loadData = async () => {
    if (!matchId) {
      setLoading(false)
      return
    }
    try {
      setLoading(true)
      setError(null)
      const [matchRes, imagesRes, catsRes] = await Promise.all([
        fetchMatch(matchId),
        fetchReferenceImages(matchId),
        fetchReferenceCategories().catch(() => ALL_FALLBACK_CATEGORIES.map((name) => ({ id: name, name }))),
      ])
      setMatch(matchRes)
      setActiveMatch(matchRes)
      setImages(imagesRes.images || [])
      if (Array.isArray(catsRes) && catsRes.length > 0) {
        setCategories(catsRes.map((c: any) => (typeof c === 'string' ? c : c.name)))
      }
      setUploadTeam((prev) =>
        prev === 'Team A' || prev === matchRes.team_a ? matchRes.team_a : prev
      )
    } catch (err: any) {
      setError(err?.message || 'Failed to load reference library.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadData()
  }, [matchId])

  const teamOptions = useMemo(() => {
    const tA = match?.team_a || 'Team A'
    const tB = match?.team_b || 'Team B'
    return [tA, tB, 'Both / Match Wide']
  }, [match])

  const filteredImages = useMemo(() => {
    return images.filter((img) => {
      if (selectedCategory !== 'All' && img.category !== selectedCategory) return false
      if (selectedTeam !== 'All' && img.team !== selectedTeam) return false
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase()
        const fileName = (img.file_name || img.filename || '').toLowerCase()
        const hay = [
          fileName,
          img.category || '',
          img.team || '',
          img.player_name || '',
          img.jersey_number || '',
          img.description || '',
          img.tags || '',
        ]
          .join(' ')
          .toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
  }, [images, selectedCategory, selectedTeam, searchQuery])

  const kitGroupCount = useMemo(
    () => images.filter((img) => KIT_AND_TEAM_CATEGORIES.includes(img.category)).length,
    [images]
  )
  const playerGroupCount = useMemo(
    () => images.filter((img) => !KIT_AND_TEAM_CATEGORIES.includes(img.category)).length,
    [images]
  )

  const clearPendingFiles = () => {
    pendingFiles.forEach((p) => URL.revokeObjectURL(p.previewUrl))
    pendingUrlsRef.current = []
    setPendingFiles([])
  }

  const stageFilesForUpload = (fileList: FileList | File[]) => {
    const incoming = Array.from(fileList)
    if (incoming.length === 0) return

    const staged: PendingFilePreview[] = incoming.map((file, idx) => {
      const url = URL.createObjectURL(file)
      pendingUrlsRef.current.push(url)
      if (!ALLOWED_MIME_TYPES.has(file.type)) {
        return {
          id: `${file.name}-${idx}-${Date.now()}`,
          file,
          previewUrl: url,
          valid: false,
          error: 'Unsupported format (use JPG, PNG, or WebP)',
        }
      }
      if (file.size > MAX_FILE_BYTES) {
        return {
          id: `${file.name}-${idx}-${Date.now()}`,
          file,
          previewUrl: url,
          valid: false,
          error: 'Exceeds 20 MB per-image limit',
        }
      }
      return {
        id: `${file.name}-${idx}-${Date.now()}`,
        file,
        previewUrl: url,
        valid: true,
      }
    })

    setPendingFiles((prev) => [...prev, ...staged])
    setUploadModalOpen(true)
    setUploadNotice(null)
  }

  const handleRemovePending = (id: string) => {
    setPendingFiles((prev) => {
      const target = prev.find((item) => item.id === id)
      if (target) {
        URL.revokeObjectURL(target.previewUrl)
      }
      return prev.filter((item) => item.id !== id)
    })
  }

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!matchId) return
    const validFiles = pendingFiles.filter((p) => p.valid)
    if (validFiles.length === 0) {
      setError('Select at least one valid JPG, PNG, or WebP image (max 20 MB each).')
      return
    }

    setIsUploading(true)
    setError(null)
    setUploadNotice(null)
    setUploadProgress({ done: 0, total: validFiles.length })

    let uploadedCount = 0
    const failedFiles: string[] = []

    for (let i = 0; i < validFiles.length; i++) {
      const item = validFiles[i]
      const formData = new FormData()
      formData.append('file', item.file)
      formData.append('team', uploadTeam)
      formData.append('category', uploadCategory)
      if (uploadPlayerName.trim()) formData.append('player_name', uploadPlayerName.trim())
      if (uploadJerseyNumber.trim()) formData.append('jersey_number', uploadJerseyNumber.trim())
      if (uploadDescription.trim()) formData.append('description', uploadDescription.trim())
      if (uploadTags.trim()) formData.append('tags', uploadTags.trim())

      try {
        await uploadReferenceImage(matchId, formData)
        uploadedCount++
      } catch {
        failedFiles.push(item.file.name)
      } finally {
        setUploadProgress({ done: i + 1, total: validFiles.length })
      }
    }

    setIsUploading(false)
    setUploadProgress(null)
    clearPendingFiles()
    setUploadPlayerName('')
    setUploadJerseyNumber('')
    setUploadDescription('')
    setUploadTags('')
    setUploadModalOpen(false)

    await loadData()
    if (failedFiles.length > 0) {
      setError(`Uploaded ${uploadedCount} image(s); failed: ${failedFiles.join(', ')}`)
    } else {
      setUploadNotice(`Successfully stored ${uploadedCount} reference image(s) for ${match?.name || 'match'}.`)
    }
  }

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return
    try {
      setDeleting(true)
      await deleteReferenceImage(deleteTarget.image_id)
      setImages((prev) => prev.filter((img) => img.image_id !== deleteTarget.image_id))
      if (previewImage?.image_id === deleteTarget.image_id) {
        setPreviewImage(null)
      }
      setDeleteTarget(null)
    } catch (err: any) {
      setError(err?.message || 'Failed to delete reference image.')
    } finally {
      setDeleting(false)
    }
  }

  if (!matchId) {
    return (
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-8">
        <FolderOpen className="w-10 h-10 text-slate-500 mx-auto mb-3" />
        <h2 className="text-lg font-semibold text-white">No Match Selected</h2>
        <p className="text-sm text-slate-400 mt-1 mb-5">
          Select a match first to organize optional team, kit, bib, or player reference photographs.
        </p>
        <Link
          to="/matches"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-sm"
        >
          Browse Matches
        </Link>
      </div>
    )
  }

  return (
    <div
      className="space-y-6"
      onDragOver={(e) => {
        e.preventDefault()
        setIsDragging(true)
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDragging(false)
      }}
      onDrop={(e) => {
        e.preventDefault()
        setIsDragging(false)
        if (e.dataTransfer.files?.length) {
          stageFilesForUpload(e.dataTransfer.files)
        }
      }}
    >
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Link to={`/matches/${matchId}`} className="hover:text-slate-200">
              {match?.name || 'Match'}
            </Link>
            <span>/</span>
            <span className="text-emerald-400 font-medium">Reference Library</span>
          </div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Match Reference Library</h1>
          <p className="text-sm text-slate-400 mt-1">
            Optional team, kit, training bib, and individual player photographs for human-verified identification.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <Link
            to={`/matches/${matchId}/processing`}
            className="px-3.5 py-2 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-900 text-slate-200 text-sm font-medium transition-colors"
          >
            Processing Config
          </Link>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 text-sm font-semibold transition-colors"
          >
            <Plus className="w-4 h-4" />
            Add Reference Images
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept="image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) {
                stageFilesForUpload(e.target.files)
                e.target.value = ''
              }
            }}
          />
        </div>
      </div>

      {/* Honest Reference Guidance */}
      <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-start gap-3">
          <Info className="w-5 h-5 text-sky-400 shrink-0 mt-0.5" />
          <div className="text-xs text-slate-300 leading-relaxed">
            <span className="font-semibold text-white">References are completely optional.</span>{' '}
            Casual or pickup footage can run tracking without pre-uploaded photos or rosters. When
            available, separate <strong className="text-slate-100">Team & Kit visual references</strong> (jerseys, bibs, shorts) from{' '}
            <strong className="text-slate-100">Individual Player photos</strong> so analysts can verify tracks consistently.
          </div>
        </div>
        <div className="flex items-center gap-2 shrink-0 text-xs tabular-nums">
          <span className="px-2.5 py-1 rounded-md bg-slate-800 border border-slate-700 text-slate-300">
            Kit / Team: <strong className="text-white">{kitGroupCount}</strong>
          </span>
          <span className="px-2.5 py-1 rounded-md bg-slate-800 border border-slate-700 text-slate-300">
            Player / Face: <strong className="text-white">{playerGroupCount}</strong>
          </span>
        </div>
      </div>

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm px-4 py-3 rounded-lg flex items-center justify-between gap-3">
          <span>{error}</span>
          <button onClick={() => setError(null)} className="text-rose-200 hover:text-white">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {uploadNotice && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-sm px-4 py-3 rounded-lg flex items-center justify-between gap-3">
          <span className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            {uploadNotice}
          </span>
          <button onClick={() => setUploadNotice(null)} className="text-emerald-200 hover:text-white">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Drag and drop zone */}
      <div
        onClick={() => fileInputRef.current?.click()}
        className={cn(
          'border-2 border-dashed rounded-xl p-6 text-center cursor-pointer transition-colors',
          isDragging
            ? 'border-emerald-400 bg-emerald-500/10'
            : 'border-slate-800 hover:border-slate-700 bg-slate-900/40'
        )}
      >
        <Upload className="w-7 h-7 text-slate-400 mx-auto mb-2" />
        <p className="text-sm font-medium text-slate-200">
          Drop multiple JPG, PNG, or WebP reference photos here, or click to select
        </p>
        <p className="text-xs text-slate-500 mt-1">
          Up to 20 MB per image. Each file is uploaded individually to `/api/matches/{'{id}'}/reference-images`.
        </p>
      </div>

      {/* Filters Bar */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-3">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <div className="relative">
            <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search filename, player, number, tag..."
              className="w-full pl-9 pr-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-emerald-500"
            />
          </div>

          <div className="flex items-center gap-2">
            <Users className="w-4 h-4 text-slate-500 shrink-0" />
            <select
              value={selectedTeam}
              onChange={(e) => setSelectedTeam(e.target.value)}
              className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-slate-100 focus:outline-none focus:border-emerald-500"
            >
              <option value="All">All Teams & Match-Wide</option>
              {teamOptions.map((team) => (
                <option key={team} value={team}>
                  {team}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <Filter className="w-4 h-4 text-slate-500 shrink-0" />
            <select
              value={selectedCategory}
              onChange={(e) => setSelectedCategory(e.target.value)}
              className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-slate-100 focus:outline-none focus:border-emerald-500"
            >
              <option value="All">All Categories ({images.length})</option>
              <optgroup label="Team & Kit Visual References">
                {categories
                  .filter((c) => KIT_AND_TEAM_CATEGORIES.includes(c))
                  .map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
              </optgroup>
              <optgroup label="Individual Player & Other References">
                {categories
                  .filter((c) => !KIT_AND_TEAM_CATEGORIES.includes(c))
                  .map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
              </optgroup>
            </select>
          </div>
        </div>
      </div>

      {/* Gallery */}
      {loading ? (
        <div className="flex items-center justify-center py-16 text-slate-400 gap-2 text-sm">
          <Loader2 className="w-5 h-5 animate-spin text-emerald-400" />
          Loading reference photographs...
        </div>
      ) : filteredImages.length === 0 ? (
        <div className="bg-slate-900/50 border border-slate-800 rounded-xl p-12 text-center">
          <ImageIcon className="w-10 h-10 text-slate-600 mx-auto mb-3" />
          <h3 className="text-base font-semibold text-white">
            {images.length === 0 ? 'No reference photographs uploaded yet' : 'No references match the current filters'}
          </h3>
          <p className="text-sm text-slate-400 mt-1 max-w-md mx-auto">
            {images.length === 0
              ? 'This match currently has zero stored reference photos. Upload team kit photos, training bib examples, or player photos whenever helpful.'
              : 'Try clearing search text or switching back to All Categories / All Teams.'}
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {filteredImages.map((img) => {
            const displayName = img.file_name || img.filename || img.image_id
            const streamUrl = `/api/reference-images/${img.image_id}/file`
            const isKitGroup = KIT_AND_TEAM_CATEGORIES.includes(img.category)

            return (
              <div
                key={img.image_id}
                className="bg-slate-900/70 border border-slate-800 rounded-xl overflow-hidden flex flex-col hover:border-slate-700 transition-colors"
              >
                <div className="relative h-44 bg-slate-950 flex items-center justify-center overflow-hidden group">
                  <img
                    src={streamUrl}
                    alt={displayName}
                    className="w-full h-full object-cover"
                    loading="lazy"
                  />
                  <div className="absolute inset-0 bg-slate-950/60 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2">
                    <button
                      type="button"
                      onClick={() => setPreviewImage(img)}
                      className="p-2 rounded-lg bg-slate-900/90 text-white hover:bg-emerald-500 hover:text-slate-950 transition-colors"
                      title="Inspect full image"
                    >
                      <Eye className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setDeleteTarget(img)}
                      className="p-2 rounded-lg bg-slate-900/90 text-rose-400 hover:bg-rose-500 hover:text-white transition-colors"
                      title="Delete reference image"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                  <span
                    className={cn(
                      'absolute top-2 left-2 px-2 py-0.5 rounded text-[11px] font-medium border backdrop-blur-sm flex items-center gap-1',
                      isKitGroup
                        ? 'bg-sky-950/80 border-sky-500/30 text-sky-300'
                        : 'bg-emerald-950/80 border-emerald-500/30 text-emerald-300'
                    )}
                  >
                    {isKitGroup ? <Shirt className="w-3 h-3" /> : <User className="w-3 h-3" />}
                    {img.category}
                  </span>
                </div>

                <div className="p-3.5 flex-1 flex flex-col justify-between space-y-2.5">
                  <div>
                    <div className="text-sm font-medium text-white truncate" title={displayName}>
                      {displayName}
                    </div>
                    <div className="text-xs text-slate-400 mt-0.5">
                      {img.team || 'Unassigned Team'}
                      {img.player_name ? ` • ${img.player_name}` : ''}
                      {img.jersey_number ? ` (#${img.jersey_number})` : ''}
                    </div>
                    {img.description && (
                      <p className="text-xs text-slate-400 mt-1.5 line-clamp-2">{img.description}</p>
                    )}
                  </div>

                  <div className="pt-2 border-t border-slate-800/80 flex items-center justify-between text-[11px] text-slate-500 tabular-nums">
                    <span>{img.file_size_kb ? `${img.file_size_kb} KB` : 'Image'}</span>
                    <span>{formatIsoTimestamp(img.created_at)}</span>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      )}

      {/* Upload Batch Modal */}
      {uploadModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl w-full max-w-2xl max-h-[90vh] overflow-y-auto shadow-2xl">
            <div className="flex items-center justify-between px-5 py-4 border-b border-slate-800">
              <div>
                <h2 className="text-lg font-semibold text-white">Upload Reference Images</h2>
                <p className="text-xs text-slate-400">
                  Assign team & category metadata applied to this upload batch.
                </p>
              </div>
              <button
                type="button"
                onClick={() => {
                  if (!isUploading) {
                    clearPendingFiles()
                    setUploadModalOpen(false)
                  }
                }}
                className="p-1.5 text-slate-400 hover:text-white rounded-lg"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <form onSubmit={handleUploadSubmit} className="p-5 space-y-4">
              {/* Pre-upload Previews */}
              {pendingFiles.length > 0 && (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-medium text-slate-300">
                      Selected Files ({pendingFiles.length})
                    </span>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="text-xs text-emerald-400 hover:text-emerald-300"
                    >
                      + Add more
                    </button>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 max-h-52 overflow-y-auto p-1">
                    {pendingFiles.map((item) => (
                      <div
                        key={item.id}
                        className={cn(
                          'relative rounded-lg border overflow-hidden bg-slate-950',
                          item.valid ? 'border-slate-800' : 'border-rose-500/50'
                        )}
                      >
                        <img
                          src={item.previewUrl}
                          alt={item.file.name}
                          className="w-full h-24 object-cover"
                        />
                        <button
                          type="button"
                          onClick={() => handleRemovePending(item.id)}
                          className="absolute top-1 right-1 p-1 rounded bg-slate-950/80 text-slate-200 hover:text-rose-400"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                        <div className="px-2 py-1 text-[11px] truncate text-slate-300">
                          {item.file.name}
                        </div>
                        {item.error && (
                          <div className="px-2 pb-1 text-[10px] text-rose-400">{item.error}</div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1.5">
                    Category Group
                  </label>
                  <select
                    value={uploadCategory}
                    onChange={(e) => setUploadCategory(e.target.value)}
                    className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-white focus:outline-none focus:border-emerald-500"
                  >
                    <optgroup label="Team & Kit Visual References">
                      {categories
                        .filter((c) => KIT_AND_TEAM_CATEGORIES.includes(c))
                        .map((cat) => (
                          <option key={cat} value={cat}>
                            {cat}
                          </option>
                        ))}
                    </optgroup>
                    <optgroup label="Individual Player & Other References">
                      {categories
                        .filter((c) => !KIT_AND_TEAM_CATEGORIES.includes(c))
                        .map((cat) => (
                          <option key={cat} value={cat}>
                            {cat}
                          </option>
                        ))}
                    </optgroup>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1.5">
                    Associated Team
                  </label>
                  <select
                    value={uploadTeam}
                    onChange={(e) => setUploadTeam(e.target.value)}
                    className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-white focus:outline-none focus:border-emerald-500"
                  >
                    {teamOptions.map((team) => (
                      <option key={team} value={team}>
                        {team}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1.5">
                    Player Name <span className="text-slate-500">(optional)</span>
                  </label>
                  <input
                    type="text"
                    value={uploadPlayerName}
                    onChange={(e) => setUploadPlayerName(e.target.value)}
                    placeholder="Leave blank for kit or group photos"
                    className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-white placeholder:text-slate-600 focus:outline-none focus:border-emerald-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1.5">
                    Jersey / Bib Number <span className="text-slate-500">(optional)</span>
                  </label>
                  <input
                    type="text"
                    value={uploadJerseyNumber}
                    onChange={(e) => setUploadJerseyNumber(e.target.value)}
                    placeholder="e.g. 10 (optional)"
                    className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-white placeholder:text-slate-600 focus:outline-none focus:border-emerald-500"
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  Notes / Description <span className="text-slate-500">(optional)</span>
                </label>
                <input
                  type="text"
                  value={uploadDescription}
                  onChange={(e) => setUploadDescription(e.target.value)}
                  placeholder="Lighting, bib color, goalkeeper distinction..."
                  className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-white placeholder:text-slate-600 focus:outline-none focus:border-emerald-500"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  Tags <span className="text-slate-500">(optional, comma-separated)</span>
                </label>
                <div className="relative">
                  <Tag className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={uploadTags}
                    onChange={(e) => setUploadTags(e.target.value)}
                    placeholder="night-lighting, home-kit, keeper"
                    className="w-full pl-9 pr-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-white placeholder:text-slate-600 focus:outline-none focus:border-emerald-500"
                  />
                </div>
              </div>

              {uploadProgress && (
                <div className="bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs text-slate-300 flex items-center justify-between">
                  <span className="flex items-center gap-2">
                    <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                    Uploading reference images...
                  </span>
                  <span className="tabular-nums font-semibold text-white">
                    {uploadProgress.done} / {uploadProgress.total}
                  </span>
                </div>
              )}

              <div className="flex justify-end gap-3 pt-2 border-t border-slate-800">
                <button
                  type="button"
                  disabled={isUploading}
                  onClick={() => {
                    clearPendingFiles()
                    setUploadModalOpen(false)
                  }}
                  className="px-4 py-2 rounded-lg border border-slate-700 text-slate-300 text-sm hover:bg-slate-800 disabled:opacity-50"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={isUploading || pendingFiles.filter((p) => p.valid).length === 0}
                  className="px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-sm disabled:opacity-50"
                >
                  {isUploading
                    ? 'Uploading...'
                    : `Upload ${pendingFiles.filter((p) => p.valid).length} Photo(s)`}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Image Preview Lightbox */}
      {previewImage && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4"
          onClick={() => setPreviewImage(null)}
        >
          <div
            className="bg-slate-900 border border-slate-800 rounded-xl max-w-3xl w-full overflow-hidden shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-4 py-3 border-b border-slate-800">
              <div className="flex items-center gap-2 text-sm font-medium text-white truncate">
                <FileImage className="w-4 h-4 text-emerald-400 shrink-0" />
                <span className="truncate">{previewImage.file_name || previewImage.filename}</span>
              </div>
              <button
                type="button"
                onClick={() => setPreviewImage(null)}
                className="p-1 text-slate-400 hover:text-white"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="bg-slate-950 flex items-center justify-center max-h-[65vh] overflow-hidden">
              <img
                src={`/api/reference-images/${previewImage.image_id}/file`}
                alt={previewImage.file_name || previewImage.filename}
                className="max-h-[65vh] object-contain"
              />
            </div>
            <div className="p-4 text-xs text-slate-300 grid grid-cols-2 sm:grid-cols-4 gap-3 border-t border-slate-800">
              <div>
                <span className="text-slate-500 block">Category</span>
                <span>{previewImage.category}</span>
              </div>
              <div>
                <span className="text-slate-500 block">Team</span>
                <span>{previewImage.team || 'Unassigned'}</span>
              </div>
              <div>
                <span className="text-slate-500 block">Player / Jersey</span>
                <span>
                  {previewImage.player_name || 'N/A'}
                  {previewImage.jersey_number ? ` (#${previewImage.jersey_number})` : ''}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Uploaded</span>
                <span>{formatIsoTimestamp(previewImage.created_at)}</span>
              </div>
            </div>
          </div>
        </div>
      )}

      <ConfirmModal
        open={Boolean(deleteTarget)}
        title="Delete reference image?"
        description={`Remove "${deleteTarget?.file_name || deleteTarget?.filename || ''}" from this match library? This deletes the file from match storage.`}
        confirmLabel="Delete Image"
        danger
        loading={deleting}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={handleConfirmDelete}
      />
    </div>
  )
}
