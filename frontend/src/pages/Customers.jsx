import React, { useEffect, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { Search, Filter, ArrowUpDown, ChevronLeft, ChevronRight } from 'lucide-react';
import { api } from '../api/client';
import { TabPills, Skeleton, EmptyState, ErrorState } from '../components/UIUtilities';
import { CustomerCard } from '../components/CustomerCard';
import { OrangeButton } from '../components/BaseComponents';

export function Customers() {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();

  // URL state
  const activeTab = searchParams.get('risk') || 'All';
  const query = searchParams.get('q') || '';
  const contractFilter = searchParams.get('contract') || '';
  const internetFilter = searchParams.get('internet') || '';
  const sortOption = searchParams.get('sort') || 'probability_desc';
  const page = parseInt(searchParams.get('page') || '1', 10);

  const [data, setData] = useState({ items: [], total: 0, page: 1, page_size: 12 });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const tabs = [
    { id: 'All', label: 'All Accounts' },
    { id: 'High', label: 'High Risk' },
    { id: 'Medium', label: 'Medium Risk' },
    { id: 'Low', label: 'Low Risk' },
    { id: 'Watchlist', label: 'Watchlist' },
  ];

  const fetchCustomers = async () => {
    try {
      setLoading(true);
      setError(null);
      const riskParam = activeTab === 'All' ? null : activeTab;
      const res = await api.getCustomers({
        risk: riskParam,
        q: query,
        contract: contractFilter,
        internet: internetFilter,
        sort: sortOption,
        page,
        pageSize: 12,
      });
      setData(res);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchCustomers();
  }, [activeTab, query, contractFilter, internetFilter, sortOption, page]);

  const updateParam = (key, value) => {
    const next = new URLSearchParams(searchParams);
    if (value) next.set(key, value);
    else next.delete(key);
    // Reset page to 1 whenever filters change
    if (key !== 'page') next.set('page', '1');
    setSearchParams(next);
  };

  const handleToggleWatchlist = async (customerId, shouldWatchlist) => {
    try {
      if (shouldWatchlist) {
        await api.addToWatchlist(customerId);
      } else {
        await api.removeFromWatchlist(customerId);
      }
      // Optimistically update card in view
      setData((prev) => ({
        ...prev,
        items: prev.items.map((c) =>
          c.customer_id === customerId ? { ...c, watchlisted: shouldWatchlist } : c
        ),
      }));
    } catch (err) {
      console.error('Failed to toggle watchlist:', err);
    }
  };

  const totalPages = Math.ceil(data.total / data.page_size) || 1;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Title & Filter Tabs */}
      <div>
        <h1 style={{ fontSize: '24px', marginBottom: '4px' }}>CUSTOMER RISK EXPLORER</h1>
        <p className="label-mono">Filter by Risk Band, Service Profile & Active Watchlist</p>
      </div>

      {/* Tab Pills */}
      <TabPills
        tabs={tabs}
        activeTab={activeTab}
        onChange={(tabId) => updateParam('risk', tabId === 'All' ? '' : tabId)}
      />

      {/* Search and Dropdown Filter Controls Bar */}
      <div
        className="panel-bordered-alt"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: 'var(--space-3)',
          alignItems: 'center',
          padding: '12px var(--space-4)',
        }}
      >
        {/* Search */}
        <div style={{ flex: '1', minWidth: '220px', position: 'relative' }}>
          <input
            type="text"
            className="input-mono"
            placeholder="Search by Customer ID..."
            value={query}
            onChange={(e) => updateParam('q', e.target.value)}
            style={{ paddingLeft: '32px', height: '36px', fontSize: '12px' }}
          />
          <Search size={16} color="var(--ink-muted)" style={{ position: 'absolute', left: '10px', top: '10px' }} />
        </div>

        {/* Contract filter */}
        <div style={{ minWidth: '150px' }}>
          <select
            className="select-mono"
            value={contractFilter}
            onChange={(e) => updateParam('contract', e.target.value)}
            style={{ height: '36px', fontSize: '12px' }}
          >
            <option value="">All Contracts</option>
            <option value="Month-to-month">Month-to-month</option>
            <option value="One year">One year</option>
            <option value="Two year">Two year</option>
          </select>
        </div>

        {/* Internet filter */}
        <div style={{ minWidth: '150px' }}>
          <select
            className="select-mono"
            value={internetFilter}
            onChange={(e) => updateParam('internet', e.target.value)}
            style={{ height: '36px', fontSize: '12px' }}
          >
            <option value="">All Internet</option>
            <option value="Fiber optic">Fiber optic</option>
            <option value="DSL">DSL</option>
            <option value="No">No Internet</option>
          </select>
        </div>

        {/* Sort */}
        <div style={{ minWidth: '160px' }}>
          <select
            className="select-mono"
            value={sortOption}
            onChange={(e) => updateParam('sort', e.target.value)}
            style={{ height: '36px', fontSize: '12px' }}
          >
            <option value="probability_desc">Risk: High to Low</option>
            <option value="probability_asc">Risk: Low to High</option>
            <option value="charges_desc">Charge: High to Low</option>
            <option value="charges_asc">Charge: Low to High</option>
            <option value="tenure_desc">Tenure: Longest</option>
            <option value="tenure_asc">Tenure: Shortest</option>
          </select>
        </div>
      </div>

      {/* Customer Count Telemetry */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span className="label-mono">
          Showing {data.items.length} of {data.total.toLocaleString()} Accounts
        </span>
        {activeTab === 'Watchlist' && (
          <span className="badge badge-demo">Persistent Watchlist View</span>
        )}
      </div>

      {/* Error state */}
      {error && <ErrorState error={error} retry={fetchCustomers} />}

      {/* Loading state */}
      {loading && !error && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(320px, 1fr))', gap: 'var(--space-4)' }}>
          {Array.from({ length: 6 }).map((_, i) => (
            <Skeleton key={i} height="220px" />
          ))}
        </div>
      )}

      {/* Card Grid */}
      {!loading && !error && data.items.length > 0 && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(320px, 1fr))', gap: 'var(--space-4)' }}>
          {data.items.map((cust) => (
            <CustomerCard
              key={cust.customer_id}
              customer={cust}
              isWatchlisted={cust.watchlisted}
              onSelect={(id) => navigate(`/customers/${encodeURIComponent(id)}`)}
              onToggleWatchlist={handleToggleWatchlist}
            />
          ))}
        </div>
      )}

      {/* Empty State */}
      {!loading && !error && data.items.length === 0 && (
        <EmptyState
          message="No customer accounts match the selected filters or search query."
          action={
            <OrangeButton size="sm" onClick={() => setSearchParams(new URLSearchParams())}>
              Reset All Filters
            </OrangeButton>
          }
        />
      )}

      {/* Pagination Controls */}
      {!loading && !error && totalPages > 1 && (
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            marginTop: 'var(--space-4)',
            paddingTop: 'var(--space-4)',
            borderTop: 'var(--border-solid)',
          }}
        >
          <button
            className="btn btn-sm"
            disabled={page <= 1}
            onClick={() => updateParam('page', String(page - 1))}
            style={{ opacity: page <= 1 ? 0.5 : 1 }}
          >
            <ChevronLeft size={14} /> Previous
          </button>
          <span className="label-mono">
            Page {page} of {totalPages}
          </span>
          <button
            className="btn btn-sm"
            disabled={page >= totalPages}
            onClick={() => updateParam('page', String(page + 1))}
            style={{ opacity: page >= totalPages ? 0.5 : 1 }}
          >
            Next <ChevronRight size={14} />
          </button>
        </div>
      )}
    </div>
  );
}
