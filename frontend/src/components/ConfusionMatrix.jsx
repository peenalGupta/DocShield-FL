import React from 'react'

function ConfusionMatrix({ data }) {
  if (!data || !data.matrix) {
    return null
  }

  const matrix = data.matrix
  const classNames = data.class_names || ['Class 0', 'Class 1', 'Class 2', 'Class 3']

  // Find max value for normalization
  const maxValue = Math.max(...matrix.flat())

  return (
    <div className="bg-white rounded-lg shadow p-6">
      <h2 className="text-xl font-semibold text-gray-900 mb-4">
        Confusion Matrix (Test Set)
      </h2>

      <div className="overflow-x-auto">
        <table className="min-w-full">
          <thead>
            <tr>
              <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase">
                Predicted →
              </th>
              {classNames.map((name, idx) => (
                <th
                  key={idx}
                  className="px-4 py-2 text-center text-xs font-medium text-gray-500 uppercase"
                >
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rowIdx) => (
              <tr key={rowIdx}>
                <td className="px-4 py-2 text-xs font-medium text-gray-700">
                  {classNames[rowIdx]}
                </td>
                {row.map((cell, colIdx) => {
                  const intensity = (cell / maxValue) * 100
                  return (
                    <td
                      key={colIdx}
                      className="px-4 py-2 text-center text-sm font-medium"
                      style={{
                        backgroundColor: `rgba(59, 130, 246, ${intensity / 100})`,
                        color: intensity > 50 ? 'white' : 'black',
                      }}
                    >
                      {cell}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {data.report && (
        <div className="mt-6">
          <h3 className="text-sm font-semibold text-gray-900 mb-2">
            Classification Report
          </h3>
          <div className="bg-gray-50 rounded p-4">
            <pre className="text-xs text-gray-700 whitespace-pre-wrap">
              {JSON.stringify(data.report, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  )
}

export default ConfusionMatrix

