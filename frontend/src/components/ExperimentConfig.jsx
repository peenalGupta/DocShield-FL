import React, { useState } from 'react'

function ExperimentConfig({ onStart, onStop, status }) {
  const [config, setConfig] = useState({
    num_rounds: 10,
    local_epochs: 3,
    batch_size: 16,
    learning_rate: 2e-5,
    model_type: 'distilbert',
    clipping_norm: 1.0,
    noise_multiplier: 0.5,
    delta: 1e-5,
  })

  const handleChange = (e) => {
    const { name, value, type } = e.target
    setConfig({
      ...config,
      [name]: type === 'number' ? parseFloat(value) : value,
    })
  }

  const handleSubmit = (e) => {
    e.preventDefault()
    onStart(config)
  }

  return (
    <div className="bg-white rounded-lg shadow p-6">
      <h2 className="text-xl font-semibold text-gray-900 mb-4">
        Experiment Configuration
      </h2>

      <form onSubmit={handleSubmit} className="space-y-4">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">
            Model Type
          </label>
          <select
            name="model_type"
            value={config.model_type}
            onChange={handleChange}
            className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            disabled={status === 'running'}
          >
            <option value="distilbert">DistilBERT</option>
            <option value="tfidf">TF-IDF + Logistic Regression</option>
          </select>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">
            Number of Rounds
          </label>
          <input
            type="number"
            name="num_rounds"
            value={config.num_rounds}
            onChange={handleChange}
            min="1"
            className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            disabled={status === 'running'}
          />
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">
            Local Epochs
          </label>
          <input
            type="number"
            name="local_epochs"
            value={config.local_epochs}
            onChange={handleChange}
            min="1"
            className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            disabled={status === 'running'}
          />
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">
            Batch Size
          </label>
          <input
            type="number"
            name="batch_size"
            value={config.batch_size}
            onChange={handleChange}
            min="1"
            className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            disabled={status === 'running'}
          />
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">
            Learning Rate
          </label>
          <input
            type="number"
            name="learning_rate"
            value={config.learning_rate}
            onChange={handleChange}
            step="1e-6"
            min="0"
            className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            disabled={status === 'running'}
          />
        </div>

        <div className="border-t pt-4">
          <h3 className="text-sm font-semibold text-gray-900 mb-3">
            Differential Privacy Settings
          </h3>

          <div className="space-y-3">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Clipping Norm
              </label>
              <input
                type="number"
                name="clipping_norm"
                value={config.clipping_norm}
                onChange={handleChange}
                step="0.1"
                min="0"
                className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                disabled={status === 'running'}
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Noise Multiplier
              </label>
              <input
                type="number"
                name="noise_multiplier"
                value={config.noise_multiplier}
                onChange={handleChange}
                step="0.1"
                min="0"
                className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                disabled={status === 'running'}
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Delta (δ)
              </label>
              <input
                type="number"
                name="delta"
                value={config.delta}
                onChange={handleChange}
                step="1e-6"
                min="0"
                className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                disabled={status === 'running'}
              />
            </div>
          </div>
        </div>

        <div className="flex gap-3 pt-4">
          <button
            type="submit"
            disabled={status === 'running'}
            className="flex-1 bg-blue-600 text-white px-4 py-2 rounded-md hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:bg-gray-400 disabled:cursor-not-allowed"
          >
            Start Experiment
          </button>

          {status === 'running' && (
            <button
              type="button"
              onClick={onStop}
              className="flex-1 bg-red-600 text-white px-4 py-2 rounded-md hover:bg-red-700 focus:outline-none focus:ring-2 focus:ring-red-500"
            >
              Stop
            </button>
          )}
        </div>
      </form>
    </div>
  )
}

export default ExperimentConfig

