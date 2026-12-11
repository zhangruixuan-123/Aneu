import {useCallback,useEffect,useRef,useState} from 'react';
import type {PointerEvent as ReactPointerEvent} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';

type Paths={stent_dir:string;coil_dir:string};
type SegmentationJob={ticket:string};
type SegmentationProgress={ticket:string;percent:number;stage:string};
type ImageInfo={frames:number;thumbAspect?:number;mask:boolean;segmentation?:SegmentationJob;outputFolder?:string;maxFrame?:number;archiveError?:string;reused?:boolean};
type Result=[number,number,number,number];
const predictionStages=['Prepare ROI','WholeROI','MaxROI','PeriWholeROI-3','PeriMaxROI-3','MICD','Z-score','Predict'] as const;
type PredictionStage=typeof predictionStages[number];
const predictionStageLabel=(stage:PredictionStage)=>stage==='Prepare ROI'?'WholeROI':stage;
const regions=['MaxROI','PeriWholeROI-3','PeriMaxROI-3'] as const;
type Region=typeof regions[number];
type RegionFrame={image:string;overlay:string;expansion?:string};
type View={x:number;y:number;scale:number};
type Gesture={id:number;mode:'zoom'|'pan';x:number;y:number;anchorX:number;anchorY:number;start:View};
const fitView:View={x:0,y:0,scale:1};
const clamp=(v:number,min:number,max:number)=>Math.min(max,Math.max(min,v));
type Frames={index:number;main:string};
type Thumbnail={index:number;image:string};
type Bridge={ready():Promise<{version:string;selections:Paths}>;
  pick(key:keyof Paths|'dsa'):Promise<ImageInfo|string|null>;
  segment(ticket:string):Promise<ImageInfo>;
  onSegmentationProgress(listener:(progress:SegmentationProgress)=>void):()=>void;
  frames(index:number,overlay:boolean):Promise<Frames>;
  thumbnails(indices:number[],overlay:boolean):Promise<Thumbnail[]>;
  regionFrame(region:Region,index:number):Promise<RegionFrame>;
  onImagePredictionStage(listener:(stage:PredictionStage)=>void):()=>void;
  runImages():Promise<{rows:Result[];maxFrame:number}>;
  save():Promise<boolean>;
  completionBeep():Promise<void>;
  saveRoi():Promise<{outputFolder:string;maxFrame:number}|null>};
declare global {interface Window{aneu:Bridge}}
const bridge=window.aneu;
const names:[keyof Paths,string][]=[['stent_dir','Stent model folder'],['coil_dir','Framing coil model folder']];
const pad=(n:number)=>String(n).padStart(3,'0');
function Glyph({coil=false}:{coil?:boolean}){
  return <img className="glyph" src={coil?'./device-coil.svg':'./device-stent.svg'} alt="" draggable={false}/>;
}
function Metric({title,subtitle,value,detail,coil=false}:{title:string;subtitle:string;value:string;detail:string;coil?:boolean}){
  return <section className="metric panel" aria-label={subtitle}>
    <div className="metric-head"><Glyph coil={coil}/><h2 lang="en">{title}</h2></div>
    <div className={'value'+(value.length>14?' long':'')+(value==='—'?' pending':'')}>{value}</div>{detail&&<p className="detail">{detail}</p>}
  </section>;
}
function ProjectionRail({count,frame,aspect,caseKey,overlay,busy,fixed,onFrame,onMove}:{count:number;frame:number;aspect:number;caseKey:string;overlay:boolean;busy:boolean;fixed:boolean;onFrame:(i:number)=>void;onMove:(n:number)=>void}){
  const list=useRef<HTMLDivElement>(null);
  const expectedScroll=useRef<number|null>(null);
  const drag=useRef<{id:number;y:number;top:number;active:boolean}|null>(null);
  const dragged=useRef(false);
  const cache=useRef<{key:string;images:Map<number,string>}>({key:'',images:new Map()});
  const [,refresh]=useState(0);
  const [position,setPosition]=useState({top:0,width:72,height:0});
  const key=caseKey+':'+overlay;
  const row=Math.max(42,Math.round((position.width-2)/aspect)+23);
  const first=Math.max(0,Math.floor(position.top/row)-3);
  const end=Math.min(count,Math.max(first,Math.ceil((position.top+position.height)/row)+3));
  const startBatch=Math.floor(first/12)*12;
  const endBatch=Math.min(count,Math.ceil(end/12)*12);

  useEffect(()=>{
    const node=list.current;
    if(!node)return;
    const measure=()=>setPosition({top:node.scrollTop,width:Math.max(24,node.clientWidth-14),height:node.clientHeight});
    const observer=new ResizeObserver(measure);
    observer.observe(node);measure();
    return ()=>observer.disconnect();
  },[]);
  useEffect(()=>{
    const node=list.current;
    if(!node||!count)return;
    const top=frame*row, bottom=top+row;
    let target=node.scrollTop;
    if(top<target)target=top;
    else if(bottom>target+node.clientHeight)target=bottom-node.clientHeight;
    if(Math.abs(target-node.scrollTop)>1){
      node.scrollTop=target;expectedScroll.current=node.scrollTop;
      setPosition(p=>({...p,top:node.scrollTop}));
    }
  },[frame,row,count,position.height,caseKey]);
  useEffect(()=>{
    if(!count||busy||endBatch<=startBatch)return;
    if(cache.current.key!==key)cache.current={key,images:new Map()};
    const active=cache.current;
    const needed=Array.from({length:endBatch-startBatch},(_,j)=>startBatch+j).filter(i=>!active.images.has(i));
    if(!needed.length)return;
    let ignore=false;
    const tick=window.setTimeout(async()=>{
      try{
        for(let i=0;i<needed.length&&!ignore;i+=16){
          const group=needed.slice(i,i+16);
          const items=await bridge.thumbnails(group,overlay);
          if(ignore||cache.current!==active)return;
          for(const item of items)active.images.set(item.index,item.image);
          refresh(v=>v+1);
        }
        if(active.images.size>144){
          for(const i of active.images.keys())if(i<startBatch-48||i>=endBatch+48)active.images.delete(i);
        }
      }catch{  }
    },25);
    return ()=>{ignore=true;window.clearTimeout(tick);};
  },[key,count,busy,startBatch,endBatch,overlay]);
  function scroll(node:HTMLDivElement){
    const top=node.scrollTop;
    setPosition(p=>p.top===top?p:{...p,top});
    const expected=expectedScroll.current;
    expectedScroll.current=null;
    if(busy||fixed||!count||(expected!==null&&Math.abs(expected-top)<1))return;
    const max=node.scrollHeight-node.clientHeight;
    if(max>0)onFrame(clamp(Math.round((top/max)*(count-1)),0,count-1));
  }
  return <aside className="rail panel" aria-label="Projection thumbnails. Scroll to browse all frames.">
    <div className="section-head rail-head"><h2>Projection sequence</h2><span>{count?pad(frame+1)+' / '+pad(count):'— / —'}</span></div>
    <div className="thumbs" ref={list} onScroll={e=>scroll(e.currentTarget)}
      onPointerDown={e=>{
        if(e.button!==0||busy||!count||!(e.target as HTMLElement).closest('.thumb-list'))return;
        dragged.current=false;drag.current={id:e.pointerId,y:e.clientY,top:e.currentTarget.scrollTop,active:false};
      }}
      onPointerMove={e=>{
        const d=drag.current;
        if(!d||d.id!==e.pointerId||e.pointerType!=='mouse')return;
        const dy=d.y-e.clientY;
        if(!d.active&&Math.abs(dy)<5)return;
        if(!d.active){d.active=true;dragged.current=true;e.currentTarget.setPointerCapture(e.pointerId);}
        e.currentTarget.scrollTop=d.top+dy;
      }}
      onPointerUp={()=>{drag.current=null;}} onPointerCancel={()=>{drag.current=null;}} onLostPointerCapture={()=>{drag.current=null;}}
      onPointerLeave={()=>{if(!drag.current?.active)drag.current=null;}}
      onClickCapture={e=>{if(e.detail&&dragged.current){e.preventDefault();e.stopPropagation();dragged.current=false;}}}
      onKeyDown={e=>{if(!fixed&&(e.key==='ArrowUp'||e.key==='ArrowDown')){e.preventDefault();onMove(e.key==='ArrowDown'?1:-1);}}}>
      <div className="thumb-list" style={{height:count*row}}>
        {Array.from({length:Math.max(0,end-first)},(_,j)=>{
          const i=first+j;
          const src=cache.current.key===key?cache.current.images.get(i):undefined;
          return <button key={i} className="thumb" style={{top:i*row,height:row-6}} aria-label={'Frame '+(i+1)} aria-pressed={i===frame}
            disabled={fixed||busy} onClick={()=>onFrame(i)}>
            <span className="thumb-media">{src&&<img draggable={false} src={src} alt=""/>}</span><span className="thumb-index">{pad(i+1)}</span>
          </button>;
        })}
      </div>
    </div>
  </aside>;
}
function App(){
  const [version,setVersion]=useState('');const [paths,setPaths]=useState<Paths>({stent_dir:'',coil_dir:''});
  const [info,setInfo]=useState<ImageInfo|null>(null),[frames,setFrames]=useState<Frames|null>(null),[frame,setFrame]=useState(0),[overlay,setOverlay]=useState(true),[imageBusy,setImageBusy]=useState(false),[epoch,setEpoch]=useState(0);
  const [imageId,setImageId]=useState(0);
  const [region,setRegion]=useState<Region|null>(null);
  const [periMode,setPeriMode]=useState<'both'|'expansion'>('both');
  const peri=region==='PeriWholeROI-3'||region==='PeriMaxROI-3';
  const showCore=!peri||periMode==='both';
  const [regionData,setRegionData]=useState<{region:Region;data:RegionFrame}|null>(null);
  const [regionError,setRegionError]=useState('');
  const [view,setView]=useState<View>(fitView);
  const [gestureMode,setGestureMode]=useState<Gesture['mode']|null>(null);
  const gesture=useRef<Gesture|null>(null);
  const viewStyle={transform:'translate('+view.x+'px,'+view.y+'px) scale('+view.scale+')'};
  const fixedRegion=region==='MaxROI'||region==='PeriMaxROI-3';
  const regionIndex=fixedRegion?0:frame;
  const regionKey=region?[epoch,region,regionIndex].join(':'):'';
  const regionReady=Boolean(info?.outputFolder&&info?.maxFrame);
  const [segmentation,setSegmentation]=useState<SegmentationJob|null>(null);
  const [segProgress,setSegProgress]=useState({percent:0,stage:'Starting segmentation'});
  const [rows,setRows]=useState<Result[]>([]),[running,setRunning]=useState(false);
  const [predictionStep,setPredictionStep]=useState<number|null>(null);
  const predictionPercent=predictionStep===null?0:Math.min(99,Math.round(100*(predictionStep+1)/predictionStages.length));
  const [roiLocation,setRoiLocation]=useState('');
  const [status,setStatus]=useState('Ready'),[error,setError]=useState('');
  const dialog=useRef<HTMLDialogElement>(null);
  const seekRef=useRef<HTMLLabelElement>(null);
  const toastRef=useRef<HTMLDivElement>(null);
  const [completion,setCompletion]=useState<{kind:'roi'|'prediction'}|null>(null);
  useEffect(()=>{
    const toast=toastRef.current;
    if(!completion||!toast)return;
    toast.showPopover();
    void bridge.completionBeep().catch(()=>{});
    const dismiss=()=>setCompletion(current=>current===completion?null:current);
    const onPointerDown=(event:PointerEvent)=>{if(event.pointerType==='mouse')dismiss();};
    window.addEventListener('pointerdown',onPointerDown,true);
    const timer=window.setTimeout(dismiss,10_000);
    return ()=>{
      window.removeEventListener('pointerdown',onPointerDown,true);
      window.clearTimeout(timer);
      toast.hidePopover();
    };
  },[completion]);
  const message=(e:unknown,fallback='The operation could not be completed. Check the selected files and try again.')=>{
    const detail=(e instanceof Error?e.message:String(e)).replace(/^Error invoking remote method '[^']+': Error:\s*/,'');
    setError(/[\p{Script=Han}]/u.test(detail)?fallback:detail);
  };
  useEffect(()=>{if(!bridge){setError('Open AneuDSAPilot from the Windows shortcut.');return;}bridge.ready().then(v=>{setVersion(v.version);setPaths(v.selections);},e=>message(e));},[]);
  useEffect(()=>{
    if(!info||imageBusy)return;
    let ignore=false;
    const tick=window.setTimeout(()=>bridge.frames(frame,overlay).then(v=>{if(!ignore)setFrames(v);},e=>{if(!ignore)message(e);}),28);
    return ()=>{ignore=true;window.clearTimeout(tick);};
  },[info,epoch,frame,overlay,imageBusy]);
  useEffect(()=>{
    if(!region||!regionReady||imageBusy)return;
    let ignore=false;
    const timer=window.setTimeout(()=>{
      bridge.regionFrame(region,regionIndex).then(async data=>{
        if(ignore)return;
        const sources=[data.image,data.overlay];
        if(data.expansion)sources.push(data.expansion);
        await Promise.all(sources.map(source=>{
          const image=new Image();image.src=source;return image.decode();
        }));
        if(!ignore){setRegionData({region,data});setRegionError('');}
      }).catch(e=>{
        if(!ignore){setRegionError(regionKey);message(e);}
      });
    },28);
    return ()=>{ignore=true;window.clearTimeout(timer);};
  },[region,regionReady,imageBusy,regionIndex,regionKey]);
  function resetView(){
    gesture.current=null;setGestureMode(null);setView(fitView);
  }
  function beginGesture(event:ReactPointerEvent<HTMLDivElement>){
    if(event.pointerType!=='mouse'||(event.button!==1&&event.button!==2))return;
    const plane=(event.target as HTMLElement).closest('.image-plane');
    if(!(plane instanceof HTMLElement)||gesture.current)return;
    event.preventDefault();
    const {clientX:x,clientY:y,pointerId:id}=event;
    const bounds=plane.getBoundingClientRect();
    const mode=event.button===2?'zoom':'pan';
    gesture.current={id,mode,x,y,anchorX:x-(bounds.left+bounds.width/2),anchorY:y-(bounds.top+bounds.height/2),start:view};
    event.currentTarget.focus({preventScroll:true});
    event.currentTarget.setPointerCapture(id);
    setGestureMode(mode);
  }
  function dragView(event:ReactPointerEvent<HTMLDivElement>){
    const active=gesture.current;
    if(!active||active.id!==event.pointerId)return;
    const {start,x,y,anchorX,anchorY,mode}=active;
    if(mode==='pan'){
      setView({scale:start.scale,x:start.x+event.clientX-x,y:start.y+event.clientY-y});
    }else{
      const scale=clamp(start.scale*Math.exp((y-event.clientY)/150),.5,8);
      const ratio=scale/start.scale;
      setView({scale,x:anchorX+(start.x-anchorX)*ratio,y:anchorY+(start.y-anchorY)*ratio});
    }
  }
  function endGesture(event:ReactPointerEvent<HTMLDivElement>){
    if(gesture.current?.id!==event.pointerId)return;
    gesture.current=null;setGestureMode(null);
  }
  function selectRegion(next:Region|null){
    resetView();
    setError('');setRegionError('');setRegionData(null);setRegion(next);
    if(next&&next!=='PeriWholeROI-3'&&info?.maxFrame)setFrame(info.maxFrame-1);
  }
  const frameCount=info?.frames??0;
  const move=useCallback((n:number)=>{
    if(frameCount>0&&!fixedRegion)setFrame(v=>Math.min(frameCount-1,Math.max(0,v+n)));
  },[frameCount,fixedRegion]);
  useEffect(()=>{
    const seek=seekRef.current;
    if(frameCount<2||imageBusy||fixedRegion)return;
    const onWheel=(event:WheelEvent)=>{
      if(event.ctrlKey||!event.deltaY)return;
      event.preventDefault();
      move(event.deltaY>0?1:-1);
    };
    seek?.addEventListener('wheel',onWheel,{passive:false});
    return ()=>seek?.removeEventListener('wheel',onWheel);
  },[frameCount,imageBusy,fixedRegion,move]);
  useEffect(()=>{
    if(!segmentation||imageBusy)return;
    let cancelled=false;
    const ticket=segmentation.ticket;
    const unsubscribe=bridge.onSegmentationProgress(progress=>{
      if(!cancelled&&progress.ticket===ticket)setSegProgress(progress);
    });
    bridge.segment(ticket).then(result=>{
      if(cancelled)return;
      setInfo(result);setOverlay(true);setEpoch(v=>v+1);
      if(result.outputFolder)setRoiLocation(result.outputFolder);
      if(result.mask)setCompletion({kind:'roi'});
      if(result.archiveError){message(result.archiveError,'The ROI loaded, but the case folder could not be saved. Check the destination and try again.');setStatus('Case folder was not saved');}
      else setStatus(result.reused?'':'All four ROI sets saved');
    },e=>{
      if(cancelled)return;
      message(e);setStatus('Segmentation did not complete');
    }).finally(()=>{
      if(!cancelled)setSegmentation(null);
    });
    return ()=>{cancelled=true;unsubscribe();};
  },[segmentation,imageBusy]);
  async function pickImage(){
    setError('');setImageBusy(true);
    try{const r=await bridge.pick('dsa');if(r&&typeof r!=='string'){
      setInfo(r);setEpoch(v=>v+1);setFrames(null);setImageId(v=>v+1);setFrame(0);setRegion(null);setRegionData(null);setRegionError('');resetView();setSegProgress({percent:0,stage:'Starting segmentation'});setRoiLocation('');
      setRows([]);
      setSegmentation(r.segmentation??null);
      setStatus('');
    }}catch(e){message(e);}finally{setImageBusy(false);}
  }
  async function pickPath(key:keyof Paths){setError('');try{const v=await bridge.pick(key);if(typeof v==='string'){
    setPaths(p=>({...p,[key]:v}));setRows([]);setStatus('Model folder updated. Run prediction again.');
  }}catch(e){message(e);}}
  async function runImages(){
    if(!info?.mask||running||imageBusy)return;
    setRunning(true);setRows([]);setError('');
    setPredictionStep(0);setStatus('Predicting · '+predictionStageLabel(predictionStages[0]));
    const unsubscribe=bridge.onImagePredictionStage(stage=>{
      const index=predictionStages.indexOf(stage);
      if(index<0)return;
      setPredictionStep(index);
      setStatus('Predicting · '+(stage==='Predict'?'Running both models':predictionStageLabel(stage)));
    });
    try{const r=await bridge.runImages();setRows(r.rows);
      setStatus('Prediction complete · MaxROI frame '+r.maxFrame);setCompletion({kind:'prediction'});
    }catch(e){message(e);setStatus('Image prediction did not complete');}finally{unsubscribe();setPredictionStep(null);setRunning(false);}
  }
  async function saveRoi(){
    if(!info?.mask||running||imageBusy)return;
    setRunning(true);setError('');setStatus('Checking and saving all four ROI sets…');
    try{const r=await bridge.saveRoi();setStatus(r?'Case folder ready · MaxROI frame '+r.maxFrame:'Case folder not saved');
      if(r){setRoiLocation(r.outputFolder);setInfo(prev=>prev?{...prev,...r}:prev);}
    }catch(e){message(e);setStatus('Case folder not saved');}finally{setRunning(false);}
  }
  async function save(){setError('');try{if(await bridge.save())setStatus('Exported '+rows.length+(rows.length===1?' row':' rows'));}catch(e){message(e);}}
  const result=rows[0];
  return <>
  <header className="toolbar">
    <div className="brand"><img src="./aneudsapilot.png" width="42" height="42" alt=""/><h1>AneuDSAPilot</h1>{version&&<span className="version">v{version}</span>}</div>
    <nav className="actions" aria-label="Workspace controls">
      <button className="import-dsa" disabled={imageBusy||!!segmentation||running||!bridge} onClick={()=>void pickImage()}>{imageBusy?'Loading…':'Load DSA'}</button>
      <button disabled={running||!bridge} onClick={()=>dialog.current?.showModal()}>Prediction Settings</button>
      <div className="prediction-action">
        <button className="primary" disabled={running||imageBusy||!info?.mask||!bridge} onClick={()=>void runImages()}>Run embolization planning</button>
        {predictionStep!==null&&<div className="prediction-progress">
          <span aria-hidden="true">Predicting progress: {predictionPercent}%</span>
          <progress aria-label="Image prediction progress" aria-valuetext={'Stage '+(predictionStep+1)+' of '+predictionStages.length+': '+predictionStageLabel(predictionStages[predictionStep])} value={predictionPercent} max={100}/>
        </div>}
      </div>
      <button disabled={!info?.mask||running||imageBusy} onClick={()=>void saveRoi()}>Save Case</button>
      <button disabled={!rows.length||running} onClick={()=>void save()}>Export CSV</button>
    </nav>
  </header>
  <main className="workspace">
    <ProjectionRail count={frameCount} frame={frame} aspect={info?.thumbAspect??1} caseKey={String(imageId)}
      overlay={Boolean(info?.mask&&overlay)} busy={imageBusy} fixed={fixedRegion} onFrame={setFrame} onMove={move}/>
    <section className="viewer panel" aria-label="DSA viewer">
      <div className="section-head"><h2>DSA Preview</h2><div className="viewer-controls">
        <button className="reset-view" onClick={resetView} disabled={view===fitView} title="Fit and center the image">Reset View</button>
        {peri&&<select className="peri-mode" aria-label="Peri-3 display mode" value={periMode} disabled={!overlay}
          onChange={e=>setPeriMode(e.target.value==='expansion'?'expansion':'both')}>
          <option value="both">Peri-3 + ROI</option>
          <option value="expansion">Peri-3 only</option>
        </select>}
        <label className="toggle"><input type="checkbox" checked={overlay} disabled={!info?.mask} onChange={e=>setOverlay(e.target.checked)}/>Show Mask</label>
      </div></div>
      <div className="roi-switch" role="group" aria-label="ROI views">
        <button aria-pressed={region===null} disabled={imageBusy} onClick={()=>region&&selectRegion(null)}>DSA</button>
        {regions.map(name=><button key={name} aria-pressed={region===name} disabled={!regionReady||imageBusy}
          title={!regionReady?'Available once the case is saved':undefined} onClick={()=>region!==name?selectRegion(name):regionError&&setEpoch(v=>v+1)}>{name}</button>)}
      </div>
      <div className={'canvas'+(gestureMode?' is-'+gestureMode:'')} tabIndex={0}
        aria-label="Image viewer. Right-click and drag to zoom; middle-click and drag to pan."
        onPointerDown={beginGesture} onPointerMove={dragView} onPointerUp={endGesture} onPointerCancel={endGesture} onLostPointerCapture={endGesture}
        onContextMenu={e=>e.preventDefault()} onAuxClick={e=>{if(e.button===1)e.preventDefault();}}
        onKeyDown={e=>{if(e.key==='Home'){e.preventDefault();resetView();}else if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();move(e.key==='ArrowLeft'?-1:1);}}}
        onWheel={e=>{if(!gesture.current&&!e.ctrlKey&&e.deltaY)move(e.deltaY>0?1:-1);}}>
        {region ? regionData?.region===region ? <div className="image-plane main-plane">
          <div className="region-layers" style={viewStyle}>
            <img draggable={false} src={regionData.data.image} alt={region+' image'}/>
            {overlay&&showCore&&<img className="roi-mask roi-core" draggable={false} src={regionData.data.overlay} alt={region+' ROI mask'}/>}
            {overlay&&peri&&regionData.data.expansion&&<img className="roi-mask roi-expansion" draggable={false} src={regionData.data.expansion} alt={region+' Peri-3 mask'}/>}
          </div>
          {overlay&&<div className={'roi-legend'+(peri?' peri-legend':'')}>
            {showCore&&<span><i/>Aneurysm ROI</span>}
            {peri&&<span><i className="legend-rim"/>Perianeurysmal ROI (3 pixels)</span>}
          </div>}
        </div> : regionError===regionKey ? <div className="empty" role="status">Preview could not be loaded. Click the selected ROI to retry.</div> : null : frames?<div className="image-plane main-plane"><img style={viewStyle} draggable={false} src={frames.main} alt={'DSA projection frame '+(frames.index+1)}/></div>:<div className="empty"><span aria-hidden="true">◫</span><strong>{imageBusy?'Loading projection sequence…':'No DSA image loaded'}</strong></div>}
      </div>
      <div className="replay-slot">{segmentation&&<section className="replay" aria-label="Automatic segmentation">
        <div><strong>AneuDSAPilot automated segmentation</strong><small className="replay-percent" lang="en">Segmentation progress: {segProgress.percent}%</small></div>
        <progress aria-label="Segmentation progress" aria-valuetext={segProgress.percent+'% · '+segProgress.stage} max={100} value={segProgress.percent}/>
      </section>}</div>
      <label className="seek" ref={seekRef} title="Drag the slider or scroll to change frames"><span>{fixedRegion?'MaxROI frame':'Projection frame'}</span><input aria-label="Projection frame" type="range" min={0} max={Math.max(0,(info?.frames||1)-1)} value={frame} disabled={!info||fixedRegion} onChange={e=>setFrame(Number(e.target.value))}/><output>{info?pad(frame+1)+'/'+info.frames:'—'}</output></label>
    </section>
    <aside className="results" aria-label="Embolization planning recommendations">
      <Metric title="Stent use recommendation" subtitle="Stent use recommendation" value={result?(result[0]?'Stent-assisted':'No stent assistance'):'—'} detail={result?'SVM score: '+result[1].toFixed(4)+' (not a probability)':''}/>
      <Metric title="Framing coil diameter recommendation" subtitle="Framing coil diameter recommendation" value={result?result[3]+' mm':'—'} detail={result?'Continuous diameter: '+result[2].toFixed(4)+' mm':''} coil/>
    </aside>
  </main>
  <footer><span role="status" title={status}>{status}</span>{roiLocation&&<span className="roi-location" title={roiLocation}><code>{roiLocation}</code></span>}<span className="research">For research use only</span></footer>
  {error&&<div className="notice" role="alert"><span>{error}</span><button aria-label="Dismiss error" onClick={()=>setError('')}>Close</button></div>}
  <div className="completion-toast" ref={toastRef} popover="manual" role="status" aria-atomic="true">
    <strong>{completion?.kind==='roi'?'AneuDSAPilot segmentation completed':completion?.kind==='prediction'?'AneuDSAPilot embolization planning complete':''}</strong>
  </div>
  <dialog ref={dialog} aria-labelledby="settings-title">
    <div className="dialog-title"><div><h2 id="settings-title">Prediction Settings</h2><p>Choose the stent and framing coil model folders for image prediction.</p></div><button onClick={()=>dialog.current?.close()} aria-label="Close prediction settings">Close</button></div>
    <div className="path-list">{names.map(([key,label])=><div className="path-row" key={key}><label htmlFor={key}>{label}</label><input id={key} readOnly value={paths[key]} placeholder="Click Browse to select a folder" title={paths[key]}/><button onClick={()=>void pickPath(key)} aria-label={'Select '+label}>Browse…</button></div>)}</div>
    {error&&<p role="alert" className="inline-error">{error}</p>}
    <div className="dialog-foot"><button className="primary" onClick={()=>dialog.current?.close()}>Done</button></div>
  </dialog></>;
}
createRoot(document.getElementById('root')!).render(<App/>);
