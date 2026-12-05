import React, { useState, useEffect } from 'react';
import { NavLink, useNavigate, useLocation } from 'react-router-dom';
import {
  LayoutDashboard,
  Users,
  Crosshair,
  Cpu,
  Calculator,
  Search,
  Bell,
  Database,
  ShieldAlert,
} from 'lucide-react';
import { api } from '../api/client';

export function TopBar({ highRiskCount = 0, dataSource = 'real' }) {
  const [searchQuery, setSearchQuery] = useState('');
  const navigate = useNavigate();

  const handleSearch = (e) => {
    e.preventDefault();
    if (searchQuery.trim()) {
      navigate(`/customers/${encodeURIComponent(searchQuery.trim())}`);
      setSearchQuery('');
    }
  };

  return (
    <header
      style={{
        height: 'var(--topbar-height)',
        background: 'var(--accent-yellow)',
        borderBottom: 'var(--border-solid)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '0 var(--space-4)',
        gap: 'var(--space-3)',
      }}
    >
      {/* Brand title */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <div
          style={{
            background: 'var(--ink)',
            color: 'var(--accent-yellow)',
            fontWeight: '700',
            padding: '2px 6px',
            fontSize: '14px',
            border: '2px solid var(--ink)',
          }}
        >
          CP
        </div>
        <span style={{ fontWeight: '700', fontSize: '15px', letterSpacing: '-0.02em' }}>
          CHURN / PLATFORM
        </span>
      </div>

      {/* Global Search Bar */}
      <form onSubmit={handleSearch} style={{ flex: '1', maxWidth: '380px', position: 'relative' }}>
        <input
          type="text"
          className="input-mono"
          placeholder="Search Customer ID (e.g. 7590-VHVEG)..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          style={{
            height: '34px',
            fontSize: '12px',
            paddingLeft: '32px',
            background: 'var(--surface)',
          }}
        />
        <Search
          size={16}
          strokeWidth={2}
          color="var(--ink)"
          style={{ position: 'absolute', left: '10px', top: '9px', pointerEvents: 'none' }}
        />
      </form>

      {/* Badges and Alerts */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
        {/* Data source badge */}
        <div
          className="badge"
          style={{
            background: dataSource === 'synthetic' ? 'var(--accent-orange)' : 'var(--surface)',
            color: 'var(--ink)',
          }}
        >
          <Database size={12} strokeWidth={2} />
          <span>{dataSource === 'synthetic' ? 'Synthetic demo data' : 'Real data'}</span>
        </div>

        {/* High risk bell count link */}
        <NavLink
          to="/customers?risk=High"
          title="View High-Risk Customers"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            background: 'var(--surface)',
            border: '2px solid var(--ink)',
            padding: '4px 10px',
            textDecoration: 'none',
            color: 'var(--ink)',
            fontWeight: '700',
            fontSize: '12px',
            boxShadow: '2px 2px 0 var(--ink)',
          }}
        >
          <Bell size={16} strokeWidth={2} color="var(--accent-orange-dark)" />
          <span>{highRiskCount} HIGH RISK</span>
        </NavLink>
      </div>
    </header>
  );
}

export function Sidebar() {
  const navItems = [
    { to: '/', label: 'Overview', icon: LayoutDashboard },
    { to: '/customers', label: 'Customers', icon: Users },
    { to: '/predict', label: 'Predict', icon: Crosshair },
    { to: '/planner', label: 'Planner', icon: Calculator },
    { to: '/models', label: 'Models', icon: Cpu },
  ];

  return (
    <aside
      className="app-sidebar"
      style={{
        width: 'var(--sidebar-width)',
        background: 'var(--surface)',
        borderRight: 'var(--border-solid)',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
      }}
    >
      <nav style={{ padding: 'var(--space-4) 0' }}>
        <div className="label-mono" style={{ padding: '0 var(--space-4) var(--space-2) var(--space-4)', fontSize: '10px' }}>
          NAVIGATION
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                className={({ isActive }) => `sidebar-link ${isActive ? 'active' : ''}`}
                style={({ isActive }) => ({
                  display: 'flex',
                  alignItems: 'center',
                  gap: '12px',
                  padding: '10px var(--space-4)',
                  fontSize: '13px',
                  fontWeight: '700',
                  textDecoration: 'none',
                  color: 'var(--ink)',
                  background: isActive ? 'var(--accent-orange)' : 'transparent',
                  borderLeft: isActive ? '4px solid var(--ink)' : '4px solid transparent',
                  transition: 'background 100ms ease',
                })}
              >
                <Icon size={18} strokeWidth={1.75} />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </div>
      </nav>

      {/* Model indicator footer in sidebar */}
      <div style={{ padding: 'var(--space-4)', borderTop: '1px solid var(--border)', fontSize: '11px' }}>
        <div className="label-mono" style={{ fontSize: '9px', marginBottom: '4px' }}>STATUS</div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <div style={{ width: '8px', height: '8px', borderRadius: '50%', background: '#2E7D32', border: '1px solid var(--ink)' }} />
          <span style={{ fontWeight: '700' }}>API ONLINE</span>
        </div>
      </div>
    </aside>
  );
}

export function StatusStrip({ modelData }) {
  const activeModel = modelData?.active_model || 'Loading...';
  const threshold = modelData?.threshold !== undefined ? modelData.threshold : '...';
  const activeStats = modelData?.models?.find((m) => m.name === activeModel);
  const rocAuc = activeStats?.roc_auc ? activeStats.roc_auc.toFixed(4) : '...';
  const prAuc = activeStats?.pr_auc ? activeStats.pr_auc.toFixed(4) : '...';

  return (
    <footer
      style={{
        height: 'var(--status-strip-height)',
        background: 'var(--accent-orange)',
        borderTop: 'var(--border-solid)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '0 var(--space-4)',
        fontSize: '11px',
        fontWeight: '700',
        letterSpacing: '0.04em',
        color: 'var(--ink)',
        overflowX: 'auto',
        whiteSpace: 'nowrap',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
        <span>ACTIVE MODEL: <span style={{ textDecoration: 'underline' }}>{activeModel}</span></span>
        <span>ROC-AUC: {rocAuc}</span>
        <span>PR-AUC: {prAuc}</span>
        <span>THRESHOLD: {threshold}</span>
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <span className="badge" style={{ background: 'var(--surface)', fontSize: '10px', padding: '1px 6px' }}>
          READ-ONLY
        </span>
      </div>
    </footer>
  );
}

export function AppShell({ children }) {
  const [overviewData, setOverviewData] = useState(null);
  const [modelData, setModelData] = useState(null);

  useEffect(() => {
    api.getOverview().then(setOverviewData).catch(() => {});
    api.getModels().then(setModelData).catch(() => {});
  }, []);

  return (
    <div
      style={{
        minHeight: '100vh',
        background: 'var(--bg-page)',
        padding: 'var(--space-4)',
        display: 'flex',
        justifyContent: 'center',
      }}
    >
      {/* Centered Max-Width App Frame */}
      <div
        style={{
          width: '100%',
          maxWidth: 'var(--frame-max-width)',
          background: 'var(--surface)',
          border: 'var(--border-solid)',
          boxShadow: 'none',
          display: 'flex',
          flexDirection: 'column',
          minHeight: 'calc(100vh - 32px)',
        }}
      >
        <TopBar
          highRiskCount={overviewData?.high_risk_count}
          dataSource={overviewData?.data_source}
        />

        {/* Main Content Layout with Sidebar */}
        <div style={{ display: 'flex', flex: '1', overflow: 'hidden' }}>
          <Sidebar />
          <main
            style={{
              flex: '1',
              padding: 'var(--space-6)',
              overflowY: 'auto',
              maxHeight: 'calc(100vh - var(--topbar-height) - var(--status-strip-height) - 36px)',
              background: 'var(--surface)',
            }}
          >
            {children}
          </main>
        </div>

        <StatusStrip modelData={modelData} />
      </div>
    </div>
  );
}
