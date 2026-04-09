# Release Notes - v2.5.0 "Smart Dashboard"

## Release Date
March 29, 2026

## Feature Summary
Version 2.5.0 introduces the **Smart Dashboard** - a redesigned main interface that provides
personalized insights, streamlined navigation, and a new workflow automation feature. The goal
is to improve user engagement and reduce time-to-task-completion.

## Key Changes
- **Redesigned main navigation**: Moved from sidebar to top-bar layout with contextual menus
- **Personalized insights panel**: Shows relevant metrics and suggestions based on user behavior
- **Workflow automation**: Users can now set up automated task sequences (e.g., auto-reports)
- **Updated checkout flow**: Simplified from 4 steps to 2 steps with inline validation
- **Backend migration**: Core API endpoints migrated from v1 to v2 (improved response format)

## Known Issues at Launch
1. **Performance**: Initial load time may be 1-2 seconds longer on the new dashboard due to
   personalization engine warm-up. Expected to stabilize after caching kicks in (~48 hours).
2. **Mobile rendering**: Some UI elements may overlap on screens smaller than 375px width.
   Fix planned for v2.5.1.
3. **API v1 deprecation**: Legacy API v1 endpoints are still active but will be removed in v2.6.0.
   Some third-party integrations may need to update their API calls.

## Rollback Plan
If critical issues arise, rollback to v2.4.3 is available via feature flag `SMART_DASHBOARD_ENABLED`.
Database migrations are backward-compatible. Estimated rollback time: 15 minutes.

## Monitoring
- Crash rate alert threshold: > 1.5%
- API latency alert threshold: p95 > 300ms
- Payment failure alert threshold: success rate < 98%
