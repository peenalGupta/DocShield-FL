import React from 'react'
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'

function MetricsDashboard({ metrics }) {
  // Prepare data for charts
  const chartData = metrics.map((m) => ({
    round: m.round,
    accuracy: m.accuracy || 0,
    loss: m.loss || 0,
    epsilon: m.epsilon || 0,
  }))

  return (
    <div className="bg-white rounded-lg shadow p-6 space-y-6">
      <h2 className="text-xl font-semibold text-gray-900">Training Metrics</h2>

      {/* Accuracy Chart */}
      <div>
        <h3 className="text-sm font-medium text-gray-700 mb-2">
          Validation Accuracy vs Round
        </h3>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="round" />
            <YAxis domain={[0, 1]} />
            <Tooltip />
            <Legend />
            <Line
              type="monotone"
              dataKey="accuracy"
              stroke="#3b82f6"
              strokeWidth={2}
              name="Accuracy"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Loss Chart */}
      <div>
        <h3 className="text-sm font-medium text-gray-700 mb-2">
          Loss vs Round
        </h3>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="round" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Line
              type="monotone"
              dataKey="loss"
              stroke="#ef4444"
              strokeWidth={2}
              name="Loss"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Epsilon Chart */}
      <div>
        <h3 className="text-sm font-medium text-gray-700 mb-2">
          Privacy Budget (ε) vs Round
        </h3>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="round" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Line
              type="monotone"
              dataKey="epsilon"
              stroke="#10b981"
              strokeWidth={2}
              name="Epsilon (ε)"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Metrics Table */}
      <div>
        <h3 className="text-sm font-medium text-gray-700 mb-2">
          Recent Rounds
        </h3>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-gray-200">
            <thead className="bg-gray-50">
              <tr>
                <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase">
                  Round
                </th>
                <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase">
                  Accuracy
                </th>
                <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase">
                  Loss
                </th>
                <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase">
                  ε
                </th>
                <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase">
                  Clients
                </th>
              </tr>
            </thead>
            <tbody className="bg-white divide-y divide-gray-200">
              {chartData.slice(-10).reverse().map((row) => (
                <tr key={row.round}>
                  <td className="px-4 py-2 text-sm text-gray-900">
                    {row.round}
                  </td>
                  <td className="px-4 py-2 text-sm text-gray-900">
                    {row.accuracy.toFixed(4)}
                  </td>
                  <td className="px-4 py-2 text-sm text-gray-900">
                    {row.loss.toFixed(4)}
                  </td>
                  <td className="px-4 py-2 text-sm text-gray-900">
                    {row.epsilon.toFixed(4)}
                  </td>
                  <td className="px-4 py-2 text-sm text-gray-900">
                    {metrics.find((m) => m.round === row.round)?.num_clients || '-'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

export default MetricsDashboard

