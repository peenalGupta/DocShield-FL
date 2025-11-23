import React, { useState, useEffect } from 'react'
import axios from 'axios'
import ExperimentConfig from './components/ExperimentConfig'
import MetricsDashboard from './components/MetricsDashboard'
import ConfusionMatrix from './components/ConfusionMatrix'
import './App.css'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

function App() {
  const [status, setStatus] = useState('idle')
  const [experimentId, setExperimentId] = useState(null)
  const [metrics, setMetrics] = useState([])
  const [finalMetrics, setFinalMetrics] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    // Poll for status updates
    const interval = setInterval(async () => {
      try {
        const response = await axios.get(`${API_BASE}/experiments/status`)
        setStatus(response.data.status)
        setExperimentId(response.data.experiment_id)
        setError(response.data.error)
        
        if (response.data.metrics) {
          setMetrics(response.data.metrics)
        }

        // Fetch final metrics if experiment completed
        if (response.data.status === 'completed' && response.data.experiment_id) {
          try {
            const metricsResponse = await axios.get(
              `${API_BASE}/experiments/${response.data.experiment_id}/metrics`
            )
            if (metricsResponse.data.final_metrics) {
              setFinalMetrics(metricsResponse.data.final_metrics)
            }
          } catch (err) {
            console.error('Error fetching final metrics:', err)
          }
        }
      } catch (err) {
        console.error('Error fetching status:', err)
      }
    }, 2000) // Poll every 2 seconds

    return () => clearInterval(interval)
  }, [])

  const handleStartExperiment = async (config) => {
    try {
      setError(null)
      const response = await axios.post(`${API_BASE}/experiments/start`, config)
      setExperimentId(response.data.experiment_id)
      setStatus('running')
      setMetrics([])
      setFinalMetrics(null)
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to start experiment')
    }
  }

  const handleStopExperiment = async () => {
    try {
      await axios.post(`${API_BASE}/experiments/stop`)
      setStatus('stopped')
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to stop experiment')
    }
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="bg-white shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <h1 className="text-3xl font-bold text-gray-900">
            HackSecureDoc-FL Dashboard
          </h1>
          <p className="mt-1 text-sm text-gray-500">
            Federated Document Classification with Central Differential Privacy
          </p>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {error && (
          <div className="mb-6 bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-1">
            <ExperimentConfig
              onStart={handleStartExperiment}
              onStop={handleStopExperiment}
              status={status}
            />
          </div>

          <div className="lg:col-span-2">
            <div className="bg-white rounded-lg shadow p-6 mb-6">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-xl font-semibold text-gray-900">
                  Experiment Status
                </h2>
                <span
                  className={`px-3 py-1 rounded-full text-sm font-medium ${
                    status === 'running'
                      ? 'bg-green-100 text-green-800'
                      : status === 'completed'
                      ? 'bg-blue-100 text-blue-800'
                      : status === 'error'
                      ? 'bg-red-100 text-red-800'
                      : 'bg-gray-100 text-gray-800'
                  }`}
                >
                  {status.toUpperCase()}
                </span>
              </div>
              {experimentId && (
                <p className="text-sm text-gray-600">
                  Experiment ID: <code className="text-xs">{experimentId}</code>
                </p>
              )}
            </div>

            {metrics.length > 0 && (
              <MetricsDashboard metrics={metrics} />
            )}

            {finalMetrics && (
              <div className="mt-6">
                <ConfusionMatrix data={finalMetrics.confusion_matrix} />
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  )
}

export default App

