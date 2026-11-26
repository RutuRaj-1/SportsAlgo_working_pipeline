// frontend/src/pages/ReferenceLibraryPage.tsx
import React, { useEffect, useState, useRef } from 'react'
import {
  Image as ImageIcon,
  Upload,
  Plus,
  Trash2,
  Search,
  Filter,
  CheckCircle2,
  AlertCircle,
  Tag,
  User,
  Hash,
  Eye,
  X,
  Layers,
  ArrowUpRight
} from 'lucide-react'
import { api } from '../services/api'
import { useMatchStore } from '../store/useMatchStore'
import type { ReferenceImage, Match } from '../types'

export const ReferenceLibraryPage: React.FC = () => {
  const { activeMatchId } = useMatchStore()
  const [match, setMatch] = useState<Match | null>(null)
  const [images, setImages] = useState<ReferenceImage[]>([])
  const [categories, setCategories] = useState<string[]>([])
  const [loading, setLoading] = useState(true)

  // Filters
  const [selectedCategory, setSelectedCategory] = useState('ALL')
  const [selectedTeam, setSelectedTeam] = useState('ALL')
  const [search, setSearch] = useState('')

  // Upload modal state
  const [uploadModalOpen, setUploadModalOpen] = useState(false)
  const [uploadFiles, setUploadFiles] = useState<File[]>([])
  const [uploadCategory, setUploadCategory] = useState('Jersey front photographs')
  const [uploadTeam, setUploadTeam] = useState('')
  const [uploadPlayer, setUploadPlayer] = useState('')
  const [uploadJersey, setUploadJersey] = useState('')
  const [uploadDesc, setUploadDesc] = useState('')
  const [uploadTags, setUploadTags] = useState('')
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadError, setUploadError] = useState<string | null>(null)

  // Preview lightbox state
  const [previewImage, setPreviewImage] = useState<ReferenceImage | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const loadData = async () => {
    if (!activeMatchId) return
    setLoading(true)
    try {
      const [matchData, imagesData, catData] = await Promise.all([
        api.getMatch(activeMatchId),
        api.listReferenceImages(activeMatchId),
        api.getReferenceCategories(),
      ])
      setMatch(matchData)
      setImages(Array.isArray(imagesData) ? imagesData : (imagesData as any).images || [])
      setCategories(catData)
      if (matchData && !uploadTeam) {
        setUploadTeam(matchData.team_a)
      }
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadData()
  }, [activeMatchId])

  const handleFileDrop = (e: React.DragEvent) => {
    e.preventDefault()
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const validFiles = Array.from(e.dataTransfer.files).filter((file) =>
        ['image/jpeg', 'image/png', 'image/webp'].includes(file.type)
      )
      setUploadFiles((prev) => [...prev, ...validFiles])
    }
  }

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const validFiles = Array.from(e.target.files).filter((file) =>
        ['image/jpeg', 'image/png', 'image/webp'].includes(file.type)
      )
      setUploadFiles((prev) => [...prev, ...validFiles])
    }
  }

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!activeMatchId || uploadFiles.length === 0) return

    setUploading(true)
    setUploadError(null)
    setUploadProgress(20)

    try {
      for (let i = 0; i < uploadFiles.length; i++) {
        const file = uploadFiles[i]
        const formData = new FormData()
        formData.append('file', file)
        formData.append('category', uploadCategory)
        formData.append('team', uploadTeam)
        formData.append('player_name', uploadPlayer)
        formData.append('jersey_number', uploadJersey)
        formData.append('description', uploadDesc)
        formData.append('tags', uploadTags)

        await api.uploadReferenceImage(activeMatchId, formData)
        setUploadProgress(Math.round(((i + 1) / uploadFiles.length) * 100))
      }

      setUploadModalOpen(false)
      setUploadFiles([])
      setUploadPlayer('')
      setUploadJersey('')
      setUploadDesc('')
      setUploadTags('')
      loadData()
    } catch (err: any) {
      setUploadError(err.message || 'Upload failed')
    } finally {
      setUploading(false)
      setUploadProgress(0)
    }
  }

  const handleDeleteImage = async (imageId: string) => {
    if (!activeMatchId) return
    if (!window.confirm('Delete this reference image?')) return
    try {
      await api.deleteReferenceImage(activeMatchId, imageId)
      loadData()
    } catch (err: any) {
      alert(`Delete failed: ${err.message}`)
    }
  }

  const filteredImages = images.filter((img) => {
    const matchesCat = selectedCategory === 'ALL' || img.category === selectedCategory
    const matchesTeam = selectedTeam === 'ALL' || img.team === selectedTeam
    const matchesSearch =
      img.filename.toLowerCase().includes(search.toLowerCase()) ||
      (img.player_name && img.player_name.toLowerCase().includes(search.toLowerCase())) ||
      (img.description && img.description.toLowerCase().includes(search.toLowerCase())) ||
      (img.tags && img.tags.toLowerCase().includes(search.toLowerCase()))
    return matchesCat && matchesTeam && matchesSearch
  })

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-2 border-b border-slate-800">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2.5">
            <ImageIcon className="w-6 h-6 text-rose-500" />
            <span>Reference Image Library</span>
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Ground-truth visual references: Team squad photos, jersey front/back, training bibs, and player headshots.
          </p>
        </div>
        <button
          onClick={() => setUploadModalOpen(true)}
          className="inline-flex items-center gap-2 px-4 py-2 rounded bg-rose-600 hover:bg-rose-500 text-white font-medium text-xs tracking-wide shadow-sm shadow-rose-950 transition-colors"
        >
          <Upload className="w-4 h-4" />
          <span>Upload Reference Photos</span>
        </button>
      </div>

      {/* Match Context Bar */}
      {match && (
        <div className="p-3.5 rounded-lg bg-[#0F1623] border border-slate-800 flex flex-wrap items-center justify-between gap-4 text-xs">
          <div className="flex items-center gap-3">
            <span className="text-slate-400 font-semibold uppercase text-[10px]">Active Match Scope:</span>
            <span className="font-bold text-white">{match.name}</span>
            <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-700 font-mono text-[11px] text-slate-300">
              {match.team_a} vs {match.team_b}
            </span>
          </div>
          <div className="text-slate-400">
            Total Assets: <strong className="text-rose-400 font-mono">{images.length}</strong> photographs registered
          </div>
        </div>
      )}

      {/* Search & Filter Controls */}
      <div className="p-4 rounded-lg bg-[#0F1623] border border-slate-800 flex flex-wrap items-center justify-between gap-4">
        {/* Search */}
        <div className="relative flex-1 min-w-[220px]">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            placeholder="Search by player, tag, jersey #, or description..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full pl-9 pr-4 py-1.5 rounded bg-slate-900 border border-slate-700/80 text-xs text-slate-100 placeholder-slate-400 focus:outline-none focus:border-rose-500"
          />
        </div>

        {/* Category Filter */}
        <div className="flex items-center gap-2">
          <span className="text-xs text-slate-400 font-medium">Category:</span>
          <select
            value={selectedCategory}
            onChange={(e) => setSelectedCategory(e.target.value)}
            className="px-2.5 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-slate-200 focus:outline-none focus:border-rose-500"
          >
            <option value="ALL">All Categories</option>
            {categories.map((cat) => (
              <option key={cat} value={cat}>{cat}</option>
            ))}
          </select>
        </div>

        {/* Team Filter */}
        {match && (
          <div className="flex items-center gap-2">
            <span className="text-xs text-slate-400 font-medium">Team:</span>
            <select
              value={selectedTeam}
              onChange={(e) => setSelectedTeam(e.target.value)}
              className="px-2.5 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-slate-200 focus:outline-none focus:border-rose-500"
            >
              <option value="ALL">All Teams</option>
              <option value={match.team_a}>{match.team_a}</option>
              <option value={match.team_b}>{match.team_b}</option>
            </select>
          </div>
        )}
      </div>

      {/* Gallery Grid */}
      {loading ? (
        <div className="text-center py-16 text-slate-400 text-xs font-mono">Loading reference gallery...</div>
      ) : filteredImages.length === 0 ? (
        <div className="p-12 text-center rounded-lg bg-[#0F1623] border border-slate-800 text-slate-400 space-y-3">
          <ImageIcon className="w-8 h-8 text-slate-400 mx-auto" />
          <div className="text-sm font-semibold text-slate-300">No reference images found</div>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            Upload team photographs, jersey front/back kits, or player portraits to establish visual ground truth for the identity engine.
          </p>
          <button
            onClick={() => setUploadModalOpen(true)}
            className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 text-xs font-medium transition-colors"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Upload Reference Photos</span>
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-4">
          {filteredImages.map((img) => (
            <div
              key={img.image_id}
              className="group rounded-lg bg-[#0F1623] border border-slate-800 hover:border-slate-700 transition-all overflow-hidden flex flex-col justify-between shadow-sm relative"
            >
              {/* Image Thumbnail Box */}
              <div
                className="aspect-square bg-slate-950 relative overflow-hidden cursor-pointer flex items-center justify-center border-b border-slate-800"
                onClick={() => setPreviewImage(img)}
              >
                {/* Real photo rendering with fallback */}
                <img
                  src={`/api/reference-images/${img.image_id}/file`}
                  alt={img.filename}
                  className="w-full h-full object-cover"
                  onError={(e) => {
                    // Hide failed image and show fallback
                    (e.target as HTMLElement).style.display = 'none';
                    const fallback = (e.target as HTMLElement).nextElementSibling as HTMLElement;
                    if (fallback) fallback.style.display = 'flex';
                  }}
                />
                <div className="w-full h-full hidden items-center justify-center bg-gradient-to-br from-slate-900 to-slate-950 p-2">
                  <div className="text-center space-y-1">
                    <div className="w-10 h-10 rounded-full bg-slate-800/80 mx-auto flex items-center justify-center text-rose-400 font-bold text-xs border border-slate-700">
                      {img.jersey_number ? `#${img.jersey_number}` : 'REF'}
                    </div>
                    <span className="text-[10px] text-slate-400 font-mono block truncate max-w-[120px]">
                      {img.filename}
                    </span>
                  </div>
                </div>

                {/* Hover overlay */}
                <div className="absolute inset-0 bg-slate-950/70 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2">
                  <span className="p-1.5 rounded-full bg-slate-800 text-white hover:bg-rose-600 transition-colors">
                    <Eye className="w-3.5 h-3.5" />
                  </span>
                </div>

                {/* Category tag badge */}
                <span className="absolute top-1.5 left-1.5 text-[9px] font-semibold px-1.5 py-0.5 rounded bg-slate-900/90 text-slate-300 border border-slate-800/80 backdrop-blur">
                  {img.category.replace(' photographs', '').replace(' references', '')}
                </span>
              </div>

              {/* Meta details */}
              <div className="p-3 space-y-1 text-xs">
                <div className="font-semibold text-slate-200 truncate" title={img.player_name || img.description || img.filename}>
                  {img.player_name || img.description || 'Reference Asset'}
                </div>
                <div className="flex items-center justify-between text-[11px] text-slate-400">
                  <span className="truncate max-w-[80px]">{img.team || 'Neutral'}</span>
                  {img.jersey_number && (
                    <span className="font-mono text-rose-300 font-semibold">#{img.jersey_number}</span>
                  )}
                </div>

                {/* Tags */}
                {img.tags && (
                  <div className="flex flex-wrap gap-1 pt-1">
                    {img.tags.split(',').slice(0, 2).map((t, idx) => (
                      <span key={idx} className="text-[9px] px-1 py-0.2 rounded bg-slate-900 text-slate-400 font-mono">
                        #{t.trim()}
                      </span>
                    ))}
                  </div>
                )}

                {/* Action button */}
                <div className="pt-2 mt-2 border-t border-slate-800/80 flex items-center justify-between">
                  <span className="text-[10px] font-mono text-slate-400">
                    {img.file_size_kb ? `${img.file_size_kb} KB` : 'Local file'}
                  </span>
                  <button
                    onClick={() => handleDeleteImage(img.image_id)}
                    title="Remove asset"
                    className="text-slate-400 hover:text-red-400 p-1 rounded hover:bg-red-950/30 transition-colors"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Upload Modal */}
      {uploadModalOpen && (
        <div className="fixed inset-0 bg-slate-950/80 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-[#0F1623] border border-slate-800 rounded-lg max-w-xl w-full p-6 space-y-5 shadow-2xl relative">
            <div className="flex items-center justify-between pb-3 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <Upload className="w-5 h-5 text-rose-500" />
                <h3 className="text-base font-bold text-white">Upload Reference Photographs</h3>
              </div>
              <button
                onClick={() => setUploadModalOpen(false)}
                className="text-slate-400 hover:text-white p-1 rounded hover:bg-slate-800"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {uploadError && (
              <div className="p-3 rounded bg-red-950/30 border border-red-800 text-red-300 text-xs">
                {uploadError}
              </div>
            )}

            <form onSubmit={handleUploadSubmit} className="space-y-4">
              {/* Dropzone */}
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={handleFileDrop}
                onClick={() => fileInputRef.current?.click()}
                className="border-2 border-dashed border-slate-700 hover:border-rose-500 rounded-lg p-6 text-center cursor-pointer bg-slate-900/40 transition-colors space-y-2"
              >
                <input
                  type="file"
                  multiple
                  ref={fileInputRef}
                  onChange={handleFileSelect}
                  accept="image/jpeg,image/png,image/webp"
                  className="hidden"
                />
                <Upload className="w-8 h-8 text-slate-400 mx-auto" />
                <div className="text-xs font-semibold text-slate-200">
                  Drag and drop reference photos here, or click to browse
                </div>
                <div className="text-[10px] text-slate-400 font-mono">
                  Supports JPEG, PNG, WEBP (Max 10MB per file)
                </div>
                {uploadFiles.length > 0 && (
                  <div className="pt-2 text-xs font-medium text-rose-400">
                    Selected {uploadFiles.length} file(s): {uploadFiles.map((f) => f.name).join(', ')}
                  </div>
                )}
              </div>

              {/* Category Dropdown */}
              <div className="space-y-1">
                <label className="text-xs font-semibold text-slate-300">Reference Category *</label>
                <select
                  value={uploadCategory}
                  onChange={(e) => setUploadCategory(e.target.value)}
                  className="w-full px-3 py-2 rounded bg-slate-900 border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-rose-500"
                >
                  {categories.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>

              {/* Team selection */}
              {match && (
                <div className="space-y-1">
                  <label className="text-xs font-semibold text-slate-300">Associated Team</label>
                  <select
                    value={uploadTeam}
                    onChange={(e) => setUploadTeam(e.target.value)}
                    className="w-full px-3 py-2 rounded bg-slate-900 border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-rose-500"
                  >
                    <option value="">(Neutral / General)</option>
                    <option value={match.team_a}>{match.team_a}</option>
                    <option value={match.team_b}>{match.team_b}</option>
                  </select>
                </div>
              )}

              {/* Player and Jersey Number */}
              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1">
                  <label className="text-xs font-semibold text-slate-300">Player Name (Optional)</label>
                  <input
                    type="text"
                    placeholder="e.g. Marcus Vance"
                    value={uploadPlayer}
                    onChange={(e) => setUploadPlayer(e.target.value)}
                    className="w-full px-3 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-slate-100 placeholder-slate-400 focus:outline-none focus:border-rose-500"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-xs font-semibold text-slate-300">Jersey Number (Optional)</label>
                  <input
                    type="text"
                    placeholder="e.g. 10"
                    value={uploadJersey}
                    onChange={(e) => setUploadJersey(e.target.value)}
                    className="w-full px-3 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-slate-100 placeholder-slate-400 focus:outline-none focus:border-rose-500"
                  />
                </div>
              </div>

              {/* Description & Tags */}
              <div className="space-y-1">
                <label className="text-xs font-semibold text-slate-300">Description & Tags</label>
                <input
                  type="text"
                  placeholder="e.g. Squad group picture before kickoff, home white kits"
                  value={uploadDesc}
                  onChange={(e) => setUploadDesc(e.target.value)}
                  className="w-full px-3 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-slate-100 placeholder-slate-400 focus:outline-none focus:border-rose-500"
                />
              </div>

              {uploading && (
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-slate-400 font-mono">
                    <span>Uploading binaries to backend storage...</span>
                    <span>{uploadProgress}%</span>
                  </div>
                  <div className="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden">
                    <div className="bg-rose-500 h-full transition-all" style={{ width: `${uploadProgress}%` }} />
                  </div>
                </div>
              )}

              {/* Actions */}
              <div className="pt-3 border-t border-slate-800 flex justify-end gap-3">
                <button
                  type="button"
                  onClick={() => setUploadModalOpen(false)}
                  className="px-4 py-2 rounded text-xs font-medium text-slate-300 hover:text-white hover:bg-slate-800"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={uploading || uploadFiles.length === 0}
                  className="px-4 py-2 rounded bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-white font-medium text-xs tracking-wide"
                >
                  {uploading ? 'Uploading...' : `Upload ${uploadFiles.length} Photo(s)`}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Lightbox / Asset Detail Modal */}
      {previewImage && (
        <div className="fixed inset-0 bg-slate-950/85 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-[#0F1623] border border-slate-800 rounded-lg max-w-lg w-full p-5 space-y-4 shadow-2xl relative">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800">
              <div className="text-sm font-bold text-white truncate max-w-[340px]">
                {previewImage.filename}
              </div>
              <button
                onClick={() => setPreviewImage(null)}
                className="text-slate-400 hover:text-white p-1 rounded hover:bg-slate-800"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="aspect-video bg-slate-950 rounded border border-slate-800 flex items-center justify-center overflow-hidden relative">
              <img
                src={`/api/reference-images/${previewImage.image_id}/file`}
                alt={previewImage.filename}
                className="w-full h-full object-contain"
                onError={(e) => {
                  (e.target as HTMLElement).style.display = 'none';
                  const fallback = (e.target as HTMLElement).nextElementSibling as HTMLElement;
                  if (fallback) fallback.style.display = 'flex';
                }}
              />
              <div className="hidden flex-col items-center justify-center p-4 text-center space-y-2">
                <div className="w-12 h-12 rounded-full bg-slate-900 mx-auto flex items-center justify-center text-rose-400 font-bold text-sm border border-slate-800">
                  {previewImage.jersey_number ? `#${previewImage.jersey_number}` : 'REF'}
                </div>
                <div className="text-xs text-slate-300 font-mono">{previewImage.filename}</div>
              </div>
            </div>

            <div className="text-xs space-y-1.5 text-slate-300 bg-slate-900/60 p-3 rounded border border-slate-800">
              <div><span className="text-slate-400">Category:</span> {previewImage.category}</div>
              {previewImage.team && <div><span className="text-slate-400">Team:</span> {previewImage.team}</div>}
              {previewImage.player_name && <div><span className="text-slate-400">Player:</span> {previewImage.player_name}</div>}
              {previewImage.jersey_number && <div><span className="text-slate-400">Jersey #:</span> #{previewImage.jersey_number}</div>}
              {previewImage.description && <div><span className="text-slate-400">Description:</span> {previewImage.description}</div>}
            </div>

            <div className="flex justify-end pt-2">
              <button
                onClick={() => setPreviewImage(null)}
                className="px-4 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs text-white"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
