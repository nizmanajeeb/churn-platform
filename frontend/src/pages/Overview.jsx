import React, { useEffect, useState } from 'react';
import {
  Users,
  Percent,
  AlertTriangle,
  DollarSign,
  TrendingUp,
  Clock,
  Layers,
  CreditCard,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
} from 'recharts';
import { api } from '../api/client';
import { KpiCard, BorderedPanel } from '../components/BaseComponents';
import { Skeleton, ErrorState } from '../components/UIUtilities';

export function Overview() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchOverview = async () => {
    try {
      setLoading(true);
      setError(null);
      const res = await api.getOverview();
      setData(res);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchOverview();
  }, []);

  if (loading) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)' }}>
          <Skeleton height="110px" />
          <Skeleton height="110px" />
          <Skeleton height="110px" />
          <Skeleton height="110px" />
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 'var(--space-6)' }}>
          <Skeleton height="320px" />
          <Skeleton height="320px" />
        </div>
      </div>
    );
  }

  if (error) {
    return <ErrorState error={error} retry={fetchOverview} />;
  }

  // Extract metrics for dynamic takeaways
  const total = data.total_customers;
  const churnPct = (data.churn_rate * 100).toFixed(1);
  const highRisk = data.high_risk_count;
  const revRisk = data.revenue_at_risk.toLocaleString('en-US', { style: 'currency', currency: 'USD' });

  // 1. Contract takeaway
  const m2m = data.churn_by_contract.find((c) => c.label === 'Month-to-month')?.rate || 0;
  const twoYr = data.churn_by_contract.find((c) => c.label === 'Two year')?.rate || 0.01;
  const contractRatio = (m2m / twoYr).toFixed(1);
  const contractTakeaway = `Month-to-month contracts churn at ${(m2m * 100).toFixed(1)}% — ${contractRatio}x higher than long-term 2-year commitments.`;

  // 2. Tenure takeaway
  const earlyTenure = data.churn_by_tenure.find((t) => t.label === '0-12 mos')?.rate || 0;
  const lateTenure = data.churn_by_tenure.find((t) => t.label === '48+ mos')?.rate || 0;
  const tenureTakeaway = `First-year onboarding risk is ${(earlyTenure * 100).toFixed(1)}%, falling steeply to ${(lateTenure * 100).toFixed(1)}% after 48 months.`;

  // 3. Risk distribution takeaway
  const highRiskPct = ((highRisk / total) * 100).toFixed(1);
  const riskTakeaway = `${highRisk.toLocaleString()} accounts (${highRiskPct}%) exceed the cost-optimal decision threshold and warrant retention action.`;

  // 4. Monthly charge takeaway
  const maxChargeBin = [...data.monthly_charge_distribution].sort((a, b) => b.churned - a.churned)[0];
  const chargeTakeaway = `Churn volume peaks in the ${maxChargeBin?.bin || '$60-90'} tier (${maxChargeBin?.churned || 0} churners), driven by premium fiber accounts.`;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Page Header */}
      <div>
        <h1 style={{ fontSize: '24px', marginBottom: '4px' }}>EXECUTIVE CHURN OVERVIEW</h1>
        <p className="label-mono">Real-Time Risk Telemetry, Cohort Analyses & Financial Exposure</p>
      </div>

      {/* 4 KPI Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)' }}>
        <KpiCard
          title="TOTAL CUSTOMERS"
          value={total.toLocaleString()}
          subtitle="Active customer accounts"
          icon={Users}
        />
        <KpiCard
          title="HISTORICAL CHURN RATE"
          value={`${churnPct}%`}
          subtitle="Ground-truth churners"
          icon={Percent}
        />
        <KpiCard
          title="HIGH-RISK CUSTOMERS"
          value={highRisk.toLocaleString()}
          subtitle="Model probability >= threshold"
          icon={AlertTriangle}
          alert={true}
        />
        <KpiCard
          title="REVENUE AT RISK"
          value={revRisk}
          subtitle="Annualized value (MonthlyCharges * 12)"
          icon={DollarSign}
          alert={true}
        />
      </div>

      {/* 4 Analytical Charts with Data-Derived Takeaways */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(460px, 1fr))', gap: 'var(--space-6)' }}>
        
        {/* Chart 1: Churn by Contract */}
        <BorderedPanel title="CHURN RATE BY CONTRACT" subtitle="Commitment Level Vulnerability">
          <div style={{ height: '240px', width: '100%' }}>
            <ResponsiveContainer>
              <BarChart data={data.churn_by_contract} margin={{ top: 10, right: 10, left: -20, bottom: 20 }}>
                <CartesianGrid strokeDasharray="2 2" stroke="var(--surface-alt)" vertical={false} />
                <XAxis dataKey="label" tick={{ fontFamily: 'var(--font-mono)', fontSize: 11, fill: 'var(--ink)' }} stroke="var(--ink)" />
                <YAxis tickFormatter={(val) => `${(val * 100).toFixed(0)}%`} tick={{ fontFamily: 'var(--font-mono)', fontSize: 11, fill: 'var(--ink)' }} stroke="var(--ink)" />
                <Tooltip
                  formatter={(val) => [`${(val * 100).toFixed(1)}%`, 'Churn Rate']}
                  contentStyle={{ background: 'var(--surface-card)', border: '2px solid var(--ink)', fontFamily: 'var(--font-mono)', fontSize: 12 }}
                />
                <Bar dataKey="rate" fill="var(--accent-orange)" stroke="var(--ink)" strokeWidth={1.5} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div style={{ marginTop: '10px', padding: '8px', background: 'var(--surface-card)', border: '1px solid var(--ink)', fontSize: '12px' }}>
            <strong>Takeaway:</strong> {contractTakeaway}
          </div>
        </BorderedPanel>

        {/* Chart 2: Churn by Tenure Bucket */}
        <BorderedPanel title="CHURN RATE BY TENURE COHORT" subtitle="Customer Lifecycle Hazard">
          <div style={{ height: '240px', width: '100%' }}>
            <ResponsiveContainer>
              <BarChart data={data.churn_by_tenure} margin={{ top: 10, right: 10, left: -20, bottom: 20 }}>
                <CartesianGrid strokeDasharray="2 2" stroke="var(--surface-alt)" vertical={false} />
                <XAxis dataKey="label" tick={{ fontFamily: 'var(--font-mono)', fontSize: 11, fill: 'var(--ink)' }} stroke="var(--ink)" />
                <YAxis tickFormatter={(val) => `${(val * 100).toFixed(0)}%`} tick={{ fontFamily: 'var(--font-mono)', fontSize: 11, fill: 'var(--ink)' }} stroke="var(--ink)" />
                <Tooltip
                  formatter={(val) => [`${(val * 100).toFixed(1)}%`, 'Churn Rate']}
                  contentStyle={{ background: 'var(--surface-card)', border: '2px solid var(--ink)', fontFamily: 'var(--font-mono)', fontSize: 12 }}
                />
                <Bar dataKey="rate" fill="var(--accent-yellow)" stroke="var(--ink)" strokeWidth={1.5} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div style={{ marginTop: '10px', padding: '8px', background: 'var(--surface-card)', border: '1px solid var(--ink)', fontSize: '12px' }}>
            <strong>Takeaway:</strong> {tenureTakeaway}
          </div>
        </BorderedPanel>

        {/* Chart 3: Risk Score Distribution */}
        <BorderedPanel title="PREDICTED RISK DISTRIBUTION" subtitle="Population Risk Density">
          <div style={{ height: '240px', width: '100%' }}>
            <ResponsiveContainer>
              <BarChart data={data.risk_distribution} margin={{ top: 10, right: 10, left: -10, bottom: 20 }}>
                <CartesianGrid strokeDasharray="2 2" stroke="var(--surface-alt)" vertical={false} />
                <XAxis dataKey="bin" tick={{ fontFamily: 'var(--font-mono)', fontSize: 10, fill: 'var(--ink)' }} stroke="var(--ink)" />
                <YAxis tick={{ fontFamily: 'var(--font-mono)', fontSize: 11, fill: 'var(--ink)' }} stroke="var(--ink)" />
                <Tooltip
                  formatter={(val) => [val, 'Customers']}
                  contentStyle={{ background: 'var(--surface-card)', border: '2px solid var(--ink)', fontFamily: 'var(--font-mono)', fontSize: 12 }}
                />
                <Bar dataKey="count" fill="var(--surface-alt)" stroke="var(--ink)" strokeWidth={1.5} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div style={{ marginTop: '10px', padding: '8px', background: 'var(--surface-card)', border: '1px solid var(--ink)', fontSize: '12px' }}>
            <strong>Takeaway:</strong> {riskTakeaway}
          </div>
        </BorderedPanel>

        {/* Chart 4: Monthly Charge Distribution (Churners vs Retained) */}
        <BorderedPanel title="MONTHLY CHARGES BREAKDOWN" subtitle="Churners vs Retained by Spend Tier">
          <div style={{ height: '240px', width: '100%' }}>
            <ResponsiveContainer>
              <BarChart data={data.monthly_charge_distribution} margin={{ top: 10, right: 10, left: -10, bottom: 20 }}>
                <CartesianGrid strokeDasharray="2 2" stroke="var(--surface-alt)" vertical={false} />
                <XAxis dataKey="bin" tick={{ fontFamily: 'var(--font-mono)', fontSize: 11, fill: 'var(--ink)' }} stroke="var(--ink)" />
                <YAxis tick={{ fontFamily: 'var(--font-mono)', fontSize: 11, fill: 'var(--ink)' }} stroke="var(--ink)" />
                <Tooltip
                  contentStyle={{ background: 'var(--surface-card)', border: '2px solid var(--ink)', fontFamily: 'var(--font-mono)', fontSize: 12 }}
                />
                <Legend wrapperStyle={{ fontFamily: 'var(--font-mono)', fontSize: 11, paddingTop: 10 }} />
                <Bar dataKey="churned" name="Churned" fill="var(--accent-orange)" stroke="var(--ink)" strokeWidth={1.5} />
                <Bar dataKey="retained" name="Retained" fill="var(--accent-yellow)" stroke="var(--ink)" strokeWidth={1.5} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div style={{ marginTop: '10px', padding: '8px', background: 'var(--surface-card)', border: '1px solid var(--ink)', fontSize: '12px' }}>
            <strong>Takeaway:</strong> {chargeTakeaway}
          </div>
        </BorderedPanel>

      </div>
    </div>
  );
}
