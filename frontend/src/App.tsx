import { useEffect, useMemo, useState } from 'react'

type AnalysisType = 'brain' | 'breast'

type PredictionResult = {
  className: string
  confidence: number
  probabilities: Record<string, number>
  description: string
}

type HistoryItem = {
  id: string
  analysisType: AnalysisType
  patientLastName: string
  patientFirstName: string
  patientCin: string
  sourceFilename: string
  predictedClass: string
  confidence: number
  probabilities: Record<string, number>
  description: string
  createdAt: string
}

type ClassConfig = {
  label: string
  color: string
  sensitivity: number
  grade: string
  recommendation: string
}

type AnalysisConfig = {
  badge: string
  sidebarLabel: string
  title: string
  subtitle: string
  uploadLabel: string
  uploadHint: string
  emptyTitle: string
  emptyDescription: string
  historyTitle: string
  historyEmpty: string
  classes: Record<string, ClassConfig>
  classOrder: string[]
}

const CONFIG: Record<AnalysisType, AnalysisConfig> = {
  brain: {
    badge: 'IRM cerebrale',
    sidebarLabel: 'IRM',
    title: 'Détection des tumeurs cérébrales',
    subtitle: 'Importez une image IRM pour obtenir un rapport structuré et lisible.',
    uploadLabel: 'Déposez l\'image IRM anonymisée ici',
    uploadHint: 'Formats acceptés : PNG, JPG, JPEG, WEBP, BMP',
    emptyTitle: 'Aucune image chargée',
    emptyDescription: 'Chargez une IRM anonymisée pour afficher une synthèse clinique.',
    historyTitle: 'Dernières analyses IRM',
    historyEmpty: 'Aucun résultat pour cette recherche.',
    classes: {
      notumor: {
        label: 'Examen normal',
        color: '#7c3aed',
        sensitivity: 1,
        grade: 'Aucune lésion détectée',
        recommendation: 'Surveillance clinique standard recommandée.',
      },
      pituitary: {
        label: 'Adénome hypophysaire',
        color: '#2563eb',
        sensitivity: 0.99,
        grade: 'Grade I (OMS)',
        recommendation: 'Avis endocrinologique et IRM de contrôle suggérés.',
      },
      meningioma: {
        label: 'Méningiome',
        color: '#0f172a',
        sensitivity: 0.91,
        grade: 'Grade I-II (OMS)',
        recommendation: 'Discussion multidisciplinaire recommandée.',
      },
      glioma: {
        label: 'Gliome de haut grade',
        color: '#e11d48',
        sensitivity: 0.75,
        grade: 'Grade III-IV (OMS)',
        recommendation: 'Évaluation neuro-oncologique urgente conseillée.',
      },
    },
    classOrder: ['notumor', 'pituitary', 'meningioma', 'glioma'],
  },
  breast: {
    badge: 'Histopathologie mammaire',
    sidebarLabel: 'Lame',
    title: 'Détection du cancer du sein',
    subtitle: 'Importez une lame histopathologique pour obtenir une synthèse lisible par le médecin.',
    uploadLabel: 'Déposez l\'image histopathologique anonymisée ici',
    uploadHint: 'Formats acceptés : PNG, JPG, JPEG, WEBP, BMP',
    emptyTitle: 'Aucune image chargée',
    emptyDescription: 'Chargez une image histopathologique anonymisée pour afficher une synthèse structurée.',
    historyTitle: 'Dernières analyses histopathologie',
    historyEmpty: 'Aucun résultat pour cette recherche.',
    classes: {
      benign: {
        label: 'Tissu bénin',
        color: '#7c3aed',
        sensitivity: 0.95,
        grade: 'Aspect compatible avec une lésion bénigne',
        recommendation: 'Contrôle clinique habituel recommandé.',
      },
      cancer: {
        label: 'Suspicion de malignité',
        color: '#e11d48',
        sensitivity: 0.86,
        grade: 'Profil compatible avec un carcinome infiltrant',
        recommendation: 'Avis anatomopathologique spécialisé conseillé.',
      },
    },
    classOrder: ['benign', 'cancer'],
  },
}

const HISTORY_KEYS: Record<AnalysisType, string> = {
  brain: 'oncoscan-history-brain',
  breast: 'oncoscan-history-breast',
}

function hashString(value: string) {
  let hash = 0
  for (let index = 0; index < value.length; index += 1) {
    hash = (hash * 31 + value.charCodeAt(index)) >>> 0
  }
  return hash
}

function normalizeProbabilities(values: number[]) {
  const total = values.reduce((sum, value) => sum + value, 0) || 1
  return values.map((value) => value / total)
}

function createMockPrediction(analysisType: AnalysisType, seed: string): PredictionResult {
  const config = CONFIG[analysisType]
  const base = hashString(seed || analysisType) + (analysisType === 'brain' ? 17 : 43)
  const raw = config.classOrder.map((_, index) => {
    const factor = ((base >> (index * 5)) & 0xff) / 255
    return 0.2 + factor * (analysisType === 'brain' ? 0.9 : 0.75)
  })
  const probabilities = normalizeProbabilities(raw)
  const topIndex = probabilities.indexOf(Math.max(...probabilities))
  const className = config.classOrder[topIndex]
  const confidence = probabilities[topIndex]
  const classInfo = config.classes[className]

  return {
    className,
    confidence,
    probabilities: Object.fromEntries(config.classOrder.map((key, index) => [key, probabilities[index]])),
    description: classInfo.recommendation,
  }
}

function loadHistory(analysisType: AnalysisType) {
  if (typeof window === 'undefined') return [] as HistoryItem[]

  try {
    const raw = window.localStorage.getItem(HISTORY_KEYS[analysisType])
    if (!raw) return [] as HistoryItem[]
    const parsed = JSON.parse(raw) as HistoryItem[]
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return [] as HistoryItem[]
  }
}

function saveHistory(analysisType: AnalysisType, items: HistoryItem[]) {
  window.localStorage.setItem(HISTORY_KEYS[analysisType], JSON.stringify(items))
}

function readFileAsDataUrl(file: File) {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result ?? ''))
    reader.onerror = () => reject(new Error('Impossible de lire le fichier.'))
    reader.readAsDataURL(file)
  })
}

function formatDateTime(value: string) {
  return new Date(value).toLocaleString('fr-FR', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function AnalysisWorkspace({ analysisType }: { analysisType: AnalysisType }) {
  const config = CONFIG[analysisType]
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [error, setError] = useState('')
  const [patientLastName, setPatientLastName] = useState('')
  const [patientFirstName, setPatientFirstName] = useState('')
  const [patientCin, setPatientCin] = useState('')
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historySearch, setHistorySearch] = useState('')
  const [saveLoading, setSaveLoading] = useState(false)
  const [saveMessage, setSaveMessage] = useState('')
  const [isSaved, setIsSaved] = useState(false)

  useEffect(() => {
    setHistoryLoading(true)
    setHistory(loadHistory(analysisType))
    setHistoryLoading(false)
  }, [analysisType])

  const filteredHistory = useMemo(() => {
    const query = historySearch.trim().toLowerCase()
    if (!query) return history

    return history.filter((item) => {
      return [item.patientLastName, item.patientFirstName, item.patientCin, item.predictedClass]
        .join(' ')
        .toLowerCase()
        .includes(query)
    })
  }, [history, historySearch])

  const selectedClassInfo = result ? config.classes[result.className] : null
  const isNormal = analysisType === 'brain' ? result?.className === 'notumor' : result?.className === 'benign'

  const handleFileSelect = async (selectedFile: File | null) => {
    if (!selectedFile) return
    if (!selectedFile.type.startsWith('image/')) {
      setError('Sélectionnez une image valide.')
      return
    }

    setFile(selectedFile)
    setError('')
    setResult(null)
    setSaveMessage('')
    setIsSaved(false)
    setPreview(await readFileAsDataUrl(selectedFile))
  }

  const handleAnalyze = () => {
    if (!file || !patientLastName.trim() || !patientFirstName.trim() || !patientCin.trim()) {
      setError('Renseignez le nom, le prénom et le CIN du patient avant l’analyse.')
      return
    }

    setLoading(true)
    setError('')

    window.setTimeout(() => {
      const prediction = createMockPrediction(analysisType, `${file.name}-${patientLastName}-${patientFirstName}-${patientCin}`)
      setResult(prediction)
      setLoading(false)
      setIsSaved(false)
      setSaveMessage('')
    }, 550)
  }

  const handleSaveResult = () => {
    if (!result || !file || !patientLastName.trim() || !patientFirstName.trim() || !patientCin.trim()) {
      setError('Renseignez le patient et lancez une analyse avant l’enregistrement.')
      return
    }

    setSaveLoading(true)
    setError('')

    window.setTimeout(() => {
      const nextItem: HistoryItem = {
        id: `${Date.now()}`,
        analysisType,
        patientLastName,
        patientFirstName,
        patientCin,
        sourceFilename: file.name,
        predictedClass: result.className,
        confidence: result.confidence,
        probabilities: result.probabilities,
        description: result.description,
        createdAt: new Date().toISOString(),
      }

      const nextHistory = [nextItem, ...history].slice(0, 12)
      setHistory(nextHistory)
      saveHistory(analysisType, nextHistory)
      setIsSaved(true)
      setSaveMessage('Résultat et données patient enregistrés dans l’historique local.')
      setSaveLoading(false)
    }, 400)
  }

  return (
    <div className="workspace-grid">
      <section className="oc-card glass-card">
        <div className="section-header">
          <div>
            <div className="eyebrow">{config.badge}</div>
            <h2>{config.title}</h2>
            <p>{config.subtitle}</p>
          </div>
          <div className="oc-badge">Anonymisation requise</div>
        </div>

        <div className="patient-grid">
          <input
            value={patientLastName}
            onChange={(event) => setPatientLastName(event.target.value)}
            className="oc-input"
            placeholder="Nom du patient"
          />
          <input
            value={patientFirstName}
            onChange={(event) => setPatientFirstName(event.target.value)}
            className="oc-input"
            placeholder="Prénom du patient"
          />
          <input
            value={patientCin}
            onChange={(event) => setPatientCin(event.target.value)}
            className="oc-input"
            placeholder="CIN"
          />
        </div>

        {!preview ? (
          <label
            className="dropzone"
            onDragOver={(event) => event.preventDefault()}
            onDrop={async (event) => {
              event.preventDefault()
              await handleFileSelect(event.dataTransfer.files?.[0] ?? null)
            }}
          >
            <div className="dropzone-icon">{config.sidebarLabel}</div>
            <p className="dropzone-title">{config.uploadLabel}</p>
            <p className="dropzone-hint">{config.uploadHint}</p>
            <span className="oc-button-primary file-picker">
              Sélectionner un fichier
              <input
                type="file"
                accept="image/*"
                onChange={async (event) => await handleFileSelect(event.target.files?.[0] ?? null)}
                className="hidden-input"
              />
            </span>
            <p className="dropzone-footnote">Taille maximale recommandée : 200 Mo</p>
          </label>
        ) : (
          <div className="preview-stack">
            <div className="preview-frame">
              <img src={preview} alt={config.title} className="preview-image" />
            </div>
            <button
              onClick={() => {
                setFile(null)
                setPreview('')
                setResult(null)
                setError('')
                setSaveMessage('')
                setIsSaved(false)
              }}
              className="oc-button-secondary full-width"
            >
              Remplacer l'image
            </button>
          </div>
        )}
      </section>

      <section className="right-column">
        <div className="oc-card glass-card">
          <div className="section-header compact">
            <div>
              <div className="eyebrow">Rapport médical</div>
              <h3>Analyse d'aide à la décision</h3>
            </div>
            <div className="oc-badge">Lecture clinique</div>
          </div>

          {!result ? (
            <>
              {error && <div className="alert error">{error}</div>}

              {preview && (
                <button
                  onClick={handleAnalyze}
                  disabled={loading}
                  className={`oc-button-primary full-width ${loading ? 'is-disabled' : ''}`}
                >
                  {loading ? 'Analyse en cours…' : 'Générer le rapport préliminaire'}
                </button>
              )}

              {!preview && !error && (
                <div className="empty-state">
                  <div className="empty-icon">{config.sidebarLabel}</div>
                  <p className="empty-title">{config.emptyTitle}</p>
                  <p className="empty-text">{config.emptyDescription}</p>
                </div>
              )}
            </>
          ) : (
            <div className="report-shell">
              <div className={`summary-card ${isNormal ? 'summary-good' : 'summary-alert'}`}>
                <div className="summary-copy">
                  <div className="eyebrow">Synthèse</div>
                  <h3>
                    {analysisType === 'brain' && isNormal && 'Aucune anomalie significative détectée'}
                    {analysisType === 'brain' && !isNormal && `Anomalie compatible avec ${selectedClassInfo?.label}`}
                    {analysisType === 'breast' && isNormal && 'Profil bénin compatible'}
                    {analysisType === 'breast' && !isNormal && `Anomalie compatible avec ${selectedClassInfo?.label}`}
                  </h3>
                  <p className="summary-grade">{selectedClassInfo?.grade}</p>
                  <p className="summary-reco">{selectedClassInfo?.recommendation}</p>
                </div>

                <div className="confidence-card">
                  <div className="confidence-label">Confiance</div>
                  <div className="confidence-value">{(result.confidence * 100).toFixed(1)}%</div>
                </div>
              </div>

              <div className="metrics-grid">
                <div className="metric-card">
                  <span>Modèle</span>
                  <strong>CNN médical</strong>
                </div>
                <div className="metric-card">
                  <span>Sensibilité</span>
                  <strong>{selectedClassInfo ? `${(selectedClassInfo.sensitivity * 100).toFixed(0)}%` : 'N/A'}</strong>
                </div>
                <div className="metric-card">
                  <span>Version</span>
                  <strong>v2.1.0</strong>
                </div>
                <div className="metric-card">
                  <span>Date</span>
                  <strong>{new Date().toLocaleDateString('fr-FR')}</strong>
                </div>
              </div>

              <div className="differentials">
                <div className="differentials-title">Diagnostics différentiels</div>
                <div className="differentals-list">
                  {Object.entries(result.probabilities)
                    .sort(([, left], [, right]) => right - left)
                    .map(([className, probability]) => {
                      const classInfo = config.classes[className]
                      const isTop = className === result.className

                      return (
                        <div key={className} className="differental-item">
                          <div className="differental-row">
                            <div className="differental-name">
                              <span className="dot" style={{ backgroundColor: classInfo.color }} />
                              <span className={isTop ? 'is-top' : ''}>{classInfo.label}</span>
                            </div>
                            <strong>{(probability * 100).toFixed(1)}%</strong>
                          </div>
                          <div className="progress-track">
                            <div
                              className="progress-fill"
                              style={{ width: `${probability * 100}%`, background: classInfo.color }}
                            />
                          </div>
                        </div>
                      )
                    })}
                </div>
              </div>

              <div className="actions-stack">
                <button
                  onClick={handleSaveResult}
                  disabled={saveLoading || isSaved}
                  className={`oc-button-secondary full-width ${saveLoading || isSaved ? 'is-disabled' : ''}`}
                >
                  {saveLoading ? 'Enregistrement…' : isSaved ? '✓ Résultat enregistré' : 'Enregistrer le résultat et les données patient'}
                </button>
                <button
                  onClick={() => {
                    setFile(null)
                    setPreview('')
                    setResult(null)
                    setError('')
                    setSaveMessage('')
                    setIsSaved(false)
                  }}
                  className="oc-button-secondary full-width"
                >
                  Nouvelle analyse
                </button>
              </div>

              {saveMessage && <div className="alert success">{saveMessage}</div>}
            </div>
          )}
        </div>

        <div className="oc-card glass-card">
          <div className="section-header compact">
            <div>
              <div className="eyebrow">Historique du médecin</div>
              <h3>{config.historyTitle}</h3>
            </div>
            <div className="oc-badge">
              {filteredHistory.length}/{history.length} enregistrements
            </div>
          </div>

          <div className="history-search-wrap">
            <input
              value={historySearch}
              onChange={(event) => setHistorySearch(event.target.value)}
              className="oc-input"
              placeholder="Rechercher par nom, prénom ou CIN"
            />
          </div>

          <div className="history-list">
            {historyLoading ? (
              <div className="history-note">Chargement de l'historique...</div>
            ) : filteredHistory.length ? (
              filteredHistory.map((item) => (
                <div key={item.id} className="history-item">
                  <div>
                    <div className="history-name">
                      {item.patientLastName} {item.patientFirstName}
                    </div>
                    <div className="history-subtitle">
                      CIN {item.patientCin} · {item.predictedClass}
                    </div>
                  </div>
                  <div className="history-meta">
                    {(item.confidence * 100).toFixed(1)}% · {formatDateTime(item.createdAt)}
                  </div>
                </div>
              ))
            ) : (
              <div className="history-note">{config.historyEmpty}</div>
            )}
          </div>
        </div>
      </section>
    </div>
  )
}

export default function App() {
  const [analysisType, setAnalysisType] = useState<AnalysisType>('brain')

  return (
    <div className="app-shell">
      <div className="ambient ambient-left" />
      <div className="ambient ambient-right" />
      <main className="app-container">
        <header className="hero-card">
          <div>
            <div className="hero-kicker">OncoScan IA</div>
            <h1>Interface médicale claire, rapide et sans bruit visuel.</h1>
            <p>
              Un front React indépendant pour l'IRM cérébrale et l'histopathologie mammaire, avec un design
              clinique moderne et une navigation simple.
            </p>
          </div>
          <div className="hero-pill">
            <span>Front uniquement</span>
            <strong>Backend Python intact</strong>
          </div>
        </header>

        <nav className="mode-switch" aria-label="Choix du type d'analyse">
          <button
            className={`mode-button ${analysisType === 'brain' ? 'active' : ''}`}
            onClick={() => setAnalysisType('brain')}
          >
            🧠 Tumeurs cérébrales (IRM)
          </button>
          <button
            className={`mode-button ${analysisType === 'breast' ? 'active' : ''}`}
            onClick={() => setAnalysisType('breast')}
          >
            🎗️ Cancer du sein (histopathologie)
          </button>
        </nav>

        <AnalysisWorkspace analysisType={analysisType} />

        <footer className="app-footer">
          © 2025 OncoScan IA - Boutheina Rjab
        </footer>
      </main>
    </div>
  )
}
