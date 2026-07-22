import './App.css';
import { useState } from 'react';
import { 
  BrainCircuit, 
  UploadCloud, 
  Rocket, 
  CheckCircle2, 
  RefreshCcw, 
  Sparkles, 
  Award,
  FileSpreadsheet,
  Activity
} from 'lucide-react';

export default function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [status, setStatus] = useState('Idle');

  const handleReset = () => {
    setFile(null);
    setResults(null);
    setLoading(false);
    setStatus('Idle');
  };

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
    }
  };

  // Connected to FastAPI backend endpoint
  const handleTrain = async () => {
    if (!file) return;

    setLoading(true);
    setStatus('Analyzing features and running Optuna trials...');

    const formData = new FormData();
    formData.append('file', file);
    formData.append('n_trials', 10); // Adjust trial count if needed

    try {
      const response = await fetch('http://localhost:8000/run-automl', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) throw new Error('AutoML pipeline execution failed');

      const data = await response.json();
      setResults(data);
      setStatus('Optimization Complete!');
    } catch (error) {
      console.error('Error:', error);
      alert('Training failed. Make sure your FastAPI backend is running on port 8000.');
      setStatus('Failed');
    } finally {
      setLoading(false);
    }
  };

  // Real API blob download trigger
  const handleDownload = async () => {
    try {
      const response = await fetch('http://localhost:8000/download');
      if (!response.ok) throw new Error('Model artifact not found.');

      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'best_model.pkl';
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (error) {
      console.error('Download failed:', error);
      alert('Could not download model. Make sure training has completed successfully.');
    }
  };

  return (
    <div className="app-container">
      <nav className="navbar">
        <div className="nav-brand">
          <BrainCircuit color="#2563eb" /> Aether AutoML
        </div>
        <button onClick={handleReset} className="btn-gradient" style={{ background: '#64748b' }}>
          <RefreshCcw size={16} /> Reset
        </button>
      </nav>

      <main style={{ maxWidth: '1000px', margin: '40px auto', padding: '0 20px' }}>
        
        <section className="glass-card" style={{ padding: '40px', marginBottom: '30px' }}>
          <h1><Sparkles size={24} color="#8b5cf6" /> Full-Dataset Optimization</h1>
          <p>Upload your entire CSV. Our pipeline will handle the preprocessing and training automatically.</p>
        </section>

        {/* Upload Zone */}
        {!file && (
          <section className="glass-card">
            <label className="upload-zone">
              <UploadCloud size={48} />
              <h3>Upload Dataset</h3>
              <p>Drag & Drop your full CSV file here</p>
              <input type="file" accept=".csv" onChange={handleFileChange} style={{ display: 'none' }} />
            </label>
          </section>
        )}

        {/* File Info */}
        {file && !loading && !results && (
          <section className="glass-card" style={{ padding: '20px', display: 'flex', alignItems: 'center', gap: '20px' }}>
            <FileSpreadsheet size={32} color="#2563eb" />
            <div>
              <h3>{file.name}</h3>
              <p>{(file.size / 1024).toFixed(2)} KB • Ready for processing</p>
            </div>
            <button className="btn-gradient" style={{ marginLeft: 'auto' }} onClick={handleTrain}>
              <Rocket size={18} /> Start Global Training
            </button>
          </section>
        )}

        {/* Processing State */}
        {loading && (
          <section className="glass-card" style={{ padding: '30px', textAlign: 'center' }}>
            <Activity size={32} color="#8b5cf6" className="spinner" /> 
            <h3>{status}</h3>
            <p style={{ marginTop: '10px', color: '#64748b' }}>Training models via backend pipeline, please wait...</p>
          </section>
        )}

        {/* Results & Download */}
        {results && (
          <section className="glass-card" style={{ padding: '30px' }}>
            <h3><CheckCircle2 size={20} color="#22c55e" /> <Award /> Optimization Complete</h3>
            <p>Your model has been successfully generated from the entire dataset.</p>
            
            <div style={{ marginTop: '20px' }}>
              <pre className="code-block">
{`# Load your optimized model
import joblib
pipeline = joblib.load("best_model.pkl")
predictions = pipeline.predict(new_data)`}
              </pre>
              <button 
                className="btn-gradient" 
                style={{ width: '100%', marginTop: '10px' }}
                onClick={handleDownload}
              >
                <FileSpreadsheet size={18} /> Download best_model.pkl
              </button>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}