from nicegui import ui,run
import plotly.graph_objects as go
import pandas as pd
from .api import service
from .config import RESULTS

def register_pages():
    @ui.page('/')
    def dashboard():
        ui.label('Industrial Digital Twin').classes('text-3xl font-bold')
        ui.label('Recorded-data replay or synthetic demo. Maintenance optimization uses illustrative assumptions.')
        with ui.row():
            ui.link('REST API documentation','/docs'); ui.link('Experimental results','/results')
        status_label=ui.label(); bar=ui.linear_progress(value=0).classes('w-full'); chart=ui.plotly(go.Figure()).classes('w-full h-80'); prediction=ui.label()
        def refresh():
            try:
                s=service.status(); status_label.set_text(f"{s['equipment_id']} | {s['source']} | {s['state']} | {s['alert']} | RMS: {s['rms']} | observations: {s['observations']}"); bar.set_value(s['severity']); fig=go.Figure()
                for name,values in service.forecast().items(): fig.add_scatter(y=[p[2] for p in values],name=name)
                fig.update_layout(title='Forecast: high vibration probability',yaxis_range=[0,1]); chart.update_figure(fig)
            except Exception as e: status_label.set_text(str(e))
        def step():
            try: service.step(); refresh()
            except Exception as e: ui.notify(str(e),type='negative')
        def reset():
            try: service.reset(); refresh()
            except Exception as e: ui.notify(str(e),type='negative')
        async def optimize():
            prediction.set_text('Optimizing synthetic scenario...')
            try:
                result=await run.io_bound(service.optimize); prediction.set_text(str(result['recommendation']))
            except Exception as e: prediction.set_text(str(e))
        with ui.row():
            ui.button('Next observation',on_click=step); ui.button('Reset replay',on_click=reset); ui.button('Optimize maintenance',on_click=optimize)
        timer=ui.timer(1,step,active=False); ui.switch('Automatic replay',on_change=lambda e: setattr(timer,'active',e.value)); refresh()
    @ui.page('/results')
    def results():
        ui.link('Back to dashboard','/'); ui.label('Experimental results').classes('text-2xl')
        for name in ['classification_results','shap_importance','rul_results','stochastic_comparison','causal_effect_results','causal_root_cause_results','counterfactual_results','recommendation']:
            path=RESULTS/f'{name}.csv'
            if path.exists():
                df=pd.read_csv(path).fillna(''); ui.label(name.replace('_',' ').title()); ui.table(columns=[{'name':c,'label':c,'field':c} for c in df],rows=df.to_dict('records')).classes('w-full')
            else: ui.label(f'{name}: train pipeline to generate')
