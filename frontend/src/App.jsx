import React, { useState } from 'react'
import { upload } from './api'
import { Bars, Stat } from './ui'

export default function App() {
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function onFile(e) {
    const file = e.target.files[0]
    if (!file) return
    setPreview(URL.createObjectURL(file))
    setResult(null); setError(''); setBusy(true)
    try {
      setResult(await upload('/predict', file))
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="page">
      <h1>Plant Disease Detector</h1>
      <p className="sub">Upload a leaf photo. The model labels it and highlights suspected lesions in red.</p>
      <div className="card">
        <input type="file" accept="image/*" onChange={onFile} />
        {busy && <p>Analysing...</p>}
        {error && <p className="error">{error}</p>}
      </div>
      {result && (
        <>
          <div className="card row">
            <Stat label="Prediction" value={result.label} />
            <Stat label="Confidence" value={`${(result.confidence * 100).toFixed(0)}%`} />
            <Stat label="Leaf area with lesions" value={`${result.lesion_percent.toFixed(1)}%`} />
          </div>
          <div className="grid">
            <div className="card"><h2>Your photo</h2><img src={preview} alt="Uploaded leaf" /></div>
            <div className="card"><h2>Lesion overlay</h2>
              <img src={`data:image/png;base64,${result.overlay_png_base64}`} alt="Leaf with lesions tinted red" />
            </div>
          </div>
          <div className="card"><h2>Class probabilities</h2>
            <Bars rows={result.probabilities.map((p) => ({ label: p.label, value: p.probability }))}
              format={(v) => `${(v * 100).toFixed(1)}%`} />
          </div>
        </>
      )}
    </div>
  )
}
