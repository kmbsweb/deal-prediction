'use client'

import { useState, useMemo } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import modelParams from './model_params.json'
import dealsData from './deals_data.json'

type Deal = {
  Licensor: string
  Licensee: string
  Indication: string
  'Total Deal Value': string
  Year: number
  Indication_Category: string
  Licensee_Type: string
  Clinical_Stage: string
  Year_Since_2023: number
  Value_Numeric: number
  Log_Value: number
}

const indicationOptions = [
  { value: 'GLP1_Obesity', label: 'GLP-1/Obesity' },
  { value: 'Genetic_Rare_RNA', label: 'Genetic/Rare/RNA' },
  { value: 'Immunology_Inflammation', label: 'Immunology/Inflammation' },
  { value: 'Infectious_Disease', label: 'Infectious Disease' },
  { value: 'Neurology_CNS', label: 'Neurology/CNS' },
  { value: 'Oncology', label: 'Oncology' },
  { value: 'Other', label: 'Other' },
]

const licenseeOptions = [
  { value: 'Global_Big_Pharma', label: 'Global Big Pharma' },
  { value: 'Japan_Korea_Pharma', label: 'Japan/Korea Pharma' },
  { value: 'Large_Biotech', label: 'Large Biotech' },
  { value: 'Other_Biotech_Specialty', label: 'Other Biotech/Specialty' },
]

const stageOptions = [
  { value: 'Phase1', label: 'Phase 1' },
  { value: 'Phase1_or2', label: 'Phase 1/2' },
  { value: 'Phase2', label: 'Phase 2' },
  { value: 'Phase2_or3', label: 'Phase 2/3' },
  { value: 'Platform_MultiStage', label: 'Platform/Multi-Stage' },
  { value: 'Preclinical', label: 'Preclinical' },
  { value: 'Preclinical_or_Phase1', label: 'Preclinical/Phase 1' },
]

export default function Home() {
  const [yearSince2023, setYearSince2023] = useState([2])
  const [indication, setIndication] = useState('')
  const [licensee, setLicensee] = useState('')
  const [stage, setStage] = useState('')

  const { median, lower, upper, waterfallData } = useMemo(() => {
    const coefs: Record<string, number> = modelParams.coefficients
    const intercept = modelParams.intercept
    const stdError = modelParams.std_error

    let logVal = intercept
    const data = [
      { name: 'Intercept', value: Math.exp(intercept), cumulative: Math.exp(intercept) }
    ]

    if (yearSince2023[0] > 0) {
      logVal += coefs.Year_Since_2023 * yearSince2023[0]
      data.push({
        name: 'Year Since 2023',
        value: Math.exp(logVal) - data[data.length - 1].cumulative,
        cumulative: Math.exp(logVal)
      })
    }

    if (indication) {
      const key = `Indication_Category_${indication}`
      if (coefs[key]) {
        logVal += coefs[key]
        data.push({
          name: indication.replace('_', '/'),
          value: Math.exp(logVal) - data[data.length - 1].cumulative,
          cumulative: Math.exp(logVal)
        })
      }
    }

    if (licensee) {
      const key = `Licensee_Type_${licensee}`
      if (coefs[key]) {
        logVal += coefs[key]
        data.push({
          name: licensee.replace('_', ' '),
          value: Math.exp(logVal) - data[data.length - 1].cumulative,
          cumulative: Math.exp(logVal)
        })
      }
    }

    if (stage) {
      const key = `Clinical_Stage_${stage}`
      if (coefs[key]) {
        logVal += coefs[key]
        data.push({
          name: stage.replace('_', '/'),
          value: Math.exp(logVal) - data[data.length - 1].cumulative,
          cumulative: Math.exp(logVal)
        })
      }
    }

    const median = Math.exp(logVal)
    const lower = Math.exp(logVal - 1.96 * stdError)
    const upper = Math.exp(logVal + 1.96 * stdError)

    const waterfallData = [...data].sort((a, b) => Math.abs(b.value) - Math.abs(a.value))

    return { median, lower, upper, waterfallData }
  }, [yearSince2023, indication, licensee, stage])

  const similarDeals = useMemo(() => {
    return (dealsData as Deal[]).filter(deal =>
      (!indication || deal.Indication_Category === indication) &&
      (!licensee || deal.Licensee_Type === licensee) &&
      (!stage || deal.Clinical_Stage === stage)
    )
  }, [indication, licensee, stage])

  const formatCurrency = (value: number) => {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD',
      minimumFractionDigits: 0,
      maximumFractionDigits: 0,
    }).format(value)
  }

  return (
    <div className="container mx-auto p-8 max-w-4xl">
      <h1 className="text-3xl font-bold mb-8">Deal Value Prediction</h1>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-8 mb-8">
        <div>
          <label className="block text-sm font-medium mb-2">Year Since 2023</label>
          <Slider
            value={yearSince2023}
            onValueChange={setYearSince2023}
            max={10}
            min={0}
            step={1}
            className="mb-2"
          />
          <span className="text-sm text-muted-foreground">{yearSince2023[0]} years</span>
        </div>

        <div>
          <label className="block text-sm font-medium mb-2">Indication Category</label>
          <Select value={indication} onValueChange={setIndication}>
            <SelectTrigger>
              <SelectValue placeholder="Select indication" />
            </SelectTrigger>
            <SelectContent>
              {indicationOptions.map(option => (
                <SelectItem key={option.value} value={option.value}>
                  {option.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div>
          <label className="block text-sm font-medium mb-2">Licensee Type</label>
          <Select value={licensee} onValueChange={setLicensee}>
            <SelectTrigger>
              <SelectValue placeholder="Select licensee" />
            </SelectTrigger>
            <SelectContent>
              {licenseeOptions.map(option => (
                <SelectItem key={option.value} value={option.value}>
                  {option.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div>
          <label className="block text-sm font-medium mb-2">Clinical Stage</label>
          <Select value={stage} onValueChange={setStage}>
            <SelectTrigger>
              <SelectValue placeholder="Select stage" />
            </SelectTrigger>
            <SelectContent>
              {stageOptions.map(option => (
                <SelectItem key={option.value} value={option.value}>
                  {option.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      <div className="bg-card p-6 rounded-lg mb-8">
        <h2 className="text-2xl font-semibold mb-4">Predicted Deal Value</h2>
        <div className="text-center">
          <div className="text-4xl font-bold text-primary mb-2">
            {formatCurrency(median)}
          </div>
          <div className="text-sm text-muted-foreground">
            95% Confidence Interval: {formatCurrency(lower)} - {formatCurrency(upper)}
          </div>
        </div>
      </div>

      <div className="bg-card p-6 rounded-lg mb-8">
        <h2 className="text-2xl font-semibold mb-4">Waterfall Chart</h2>
        <ResponsiveContainer width="100%" height={400}>
          <BarChart data={waterfallData} layout="vertical" margin={{ left: 40, right: 20 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" tickFormatter={formatCurrency} />
            <YAxis type="category" dataKey="name" width={160} />
            <Tooltip formatter={(value: number) => [formatCurrency(value), 'Incremental Value']} />
            <Bar dataKey="value" fill="#1e3a8a" radius={[0, 8, 8, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="bg-card p-6 rounded-lg">
        <h2 className="text-2xl font-semibold mb-4">Similar Deals ({similarDeals.length})</h2>
        <div className="space-y-2 max-h-96 overflow-y-auto">
          {similarDeals.slice(0, 10).map((deal, index) => (
            <div key={index} className="flex justify-between items-center p-3 bg-muted rounded">
              <div>
                <div className="font-medium">{deal.Licensor} → {deal.Licensee}</div>
                <div className="text-sm text-muted-foreground">
                  {deal.Indication} • {deal.Clinical_Stage} • {deal.Year}
                </div>
              </div>
              <div className="font-semibold">{deal['Total Deal Value']}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}