"""Reference event matching for chronologically emitted alarms."""
import numpy as np


def assess_warnings(origins,triggers,events,boundary):
    origins=np.asarray(origins);triggers=np.asarray(triggers,bool)
    assert len(origins)==len(triggers) and np.all(np.diff(origins)>0)
    assert all(not any(s-1e-9<=t<=e+1e-9 for s,e in events) for t in origins)
    alarms=[];event_rows=[]
    for t in origins[triggers]:
        next_events=[(s,e) for s,e in events if s>t+1e-9]
        next_onset=next_events[0][0] if next_events else None
        alarms.append({'warning_time':float(t),'next_reference_onset':next_onset,
                       'before_next_event':bool(next_events),'lead_seconds':next_onset-float(t) if next_events else None})
    for k,(s,e) in enumerate(events):
        if s<boundary:continue  # ongoing events at boundary are not new forecast targets
        previous_end=events[k-1][1] if k else -np.inf
        # Test-boundary samples are eligible; reference-event endpoints are not.
        hits=[a['warning_time'] for a in alarms if a['warning_time']>=boundary-1e-9
              and a['warning_time']>previous_end+1e-9 and a['warning_time']<s-1e-9]
        eligible=origins[(origins>=boundary-1e-9)&(origins>previous_end+1e-9)&(origins<s-1e-9)]
        first=min(hits) if hits else None
        event_rows.append({'reference_onset':s,'reference_end':e,'previous_reference_end':previous_end if np.isfinite(previous_end) else None,
                           'eligible_origins':int(len(eligible)),'warned_before':bool(hits),'first_warning':first,
                           'lead_seconds':s-first if hits else None,'warning_count':len(hits)})
    covered=sum(r['warned_before'] for r in event_rows)
    summary={'n_test_events':len(event_rows),'events_warned_before':covered,'events_missed':len(event_rows)-covered,
             'event_coverage':covered/len(event_rows) if event_rows else None,'n_warnings':len(alarms),
             'warnings_without_later_observed_onset':sum(a['next_reference_onset'] is None for a in alarms),
             'all_origins_non_fog':True,'criterion':'previous reference end < warning time < next reference onset; no maximum lead',
             'screening':'Offline reference labels select normal test origins; not a deployable normal-state detector',
             'reference':'Cycle-defined algorithmic reference, not independent clinical ground truth'}
    return summary,alarms,event_rows
