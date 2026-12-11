const {app,BrowserWindow,dialog,ipcMain,shell}=require('electron');
const {spawn}=require('node:child_process');
const path=require('node:path');
const fs=require('node:fs/promises');
const {existsSync,createReadStream}=require('node:fs');
const os=require('node:os');
const {randomUUID,createHash}=require('node:crypto');
const {pathToFileURL}=require('node:url');
const backendDir=path.resolve(__dirname,'..','backend');
const envRoot=path.join(os.homedir(),'.conda','envs','lasso');
const python=path.join(envRoot,'pythonw.exe');
const ui=path.join(__dirname,'dist','index.html');
const version=require('./package.json').version;
const windowsEnv={...process.env,PATH:[path.join(envRoot,'Library','bin'),path.join(envRoot,'Scripts'),process.env.PATH||''].join(path.delimiter),PYTHONIOENCODING:'utf-8'};
const segmentationEnv={...windowsEnv,PATH:[path.join(envRoot,'Library','bin'),path.join(envRoot,'..','nnUNeT','Library','bin'),windowsEnv.PATH].join(path.delimiter)};
delete windowsEnv.PYTHONPATH;
delete windowsEnv.PYTHONHOME;
const defaults=require('./paths.cjs');
let win, selections={...defaults}, results=[], previewQueue=Promise.resolve(), runBusy=false;
let previewChild=null, waiting=null, receive='';
let hasVolume=false;
const IMAGE_STAGES=['Prepare ROI','WholeROI','MaxROI','PeriWholeROI-3','PeriMaxROI-3','MICD','Z-score','Predict'];
const imageRoot=process.env.ANEUDSAPILOT_DSA_DIR || path.resolve(__dirname,'..','data','3D_images');
const caseRoot=process.env.ANEUDSAPILOT_OUTPUT_DIR || path.resolve(__dirname,'..','outputs','live_segmentation');
async function hashFile(file){
  const h=createHash('sha256');
  for await(const chunk of createReadStream(file))h.update(chunk);
  return h.digest('hex');
}
async function resolveDsa(selected){
  if(selected.toLowerCase().endsWith('.nii.gz'))return selected;
  const m=path.basename(selected).match(/^(.+)\.nii\(\d+\)\.gz$/i);
  if(!m)throw Error('Select a .nii.gz DSA image.');
  const standard=path.join(imageRoot,m[1]+'.nii.gz');
  if(!existsSync(standard)||await hashFile(selected)!==await hashFile(standard))
    throw Error('The numbered copy could not be verified. Select the original DSA .nii.gz file.');
  return standard;
}

const previewRegions=new Set(['MaxROI','PeriWholeROI-3','PeriMaxROI-3']);
let lastImage='', activeSegmentation=null, loadingImage=false, readyPair=null, roiArchive=null;
let segmentationChild=null, pendingMask=null;

async function discardMask(mask){
  if(!mask)return;
  await fs.unlink(mask.file).catch(()=>{});
  await fs.rmdir(mask.dir).catch(()=>{});
}
async function clearPendingMask(){
  const mask=pendingMask;
  pendingMask=null;
  await discardMask(mask);
}

function useArchive(result){
  readyPair={image_path:result.imagePath,mask_path:result.maskPath};
  roiArchive={folder:result.outputFolder,name:path.basename(result.imagePath),maxFrame:result.maxFrame};
}

function startPython(name) {
  if(!existsSync(python)) throw Error('The local Conda lasso Python environment was not found.');
  return spawn(python,['-B',path.join(backendDir,name)],{cwd:backendDir,env:name==='segmentation_worker.py'?segmentationEnv:windowsEnv,windowsHide:true,shell:false,stdio:['pipe','pipe','pipe']});
}
function segment(input, onProgress) {
  return new Promise((resolve,reject)=>{
    const child=startPython('segmentation_worker.py');
    segmentationChild=child;
    let receive='', result=null, invalid=false, timedOut=false, lastProgress=0;
    const timer=setTimeout(()=>{timedOut=true;child.kill();},1800000);
    child.stdout.setEncoding('utf8').on('data',chunk=>{
      receive+=chunk;
      if(receive.length>65536){invalid=true;child.kill();return;}
      let pos;
      while((pos=receive.indexOf('\n'))>=0){
        const line=receive.slice(0,pos);receive=receive.slice(pos+1);
        try {
          const event=JSON.parse(line);
          if(Number.isInteger(event.progress)&&event.progress>=lastProgress&&event.progress<=96
             &&typeof event.stage==='string'&&event.stage.length<=64) {
            lastProgress=event.progress;onProgress(lastProgress,event.stage);
          } else if(typeof event.ok==='boolean'&&!result) result=event;
          else {invalid=true;child.kill();return;}
        } catch {invalid=true;child.kill();return;}
      }
    });
    child.stderr.resume();
    child.stdin.on('error',()=>{});
    child.on('error',()=>reject(Error('Could not start the segmentation backend.')));
    child.on('close',code=>{
      clearTimeout(timer);
      if(segmentationChild===child)segmentationChild=null;
      if(timedOut)return reject(Error('Segmentation timed out and was stopped.'));
      if(code!==0||invalid||!result)return reject(Error('The segmentation backend stopped unexpectedly.'));
      if(!result.ok)return reject(Error(typeof result.error==='string'?result.error.slice(0,500):'Segmentation failed.'));
      resolve();
    });
    child.stdin.end(JSON.stringify(input),'utf8');
  });
}

function predict(input, worker, onStage=null) {
  return new Promise((resolve,reject)=>{
    const child=startPython(worker); let output='', capped=false, stageIndex=-1;
    const timer=setTimeout(()=>{child.kill(); reject(Error('The operation timed out and the background process was stopped.'));},300000);
    child.stdout.setEncoding('utf8').on('data',chunk=>{
      output+=chunk;
      if(output.length>32000000){capped=true;child.kill();return;}
      if(!onStage)return;
      while(stageIndex+1<IMAGE_STAGES.length){
        const nl=output.indexOf('\n');
        if(nl<0)break;
        let event;
        try{event=JSON.parse(output.slice(0,nl));}catch{break;}
        if(event?.stage!==IMAGE_STAGES[stageIndex+1])break;
        output=output.slice(nl+1);
        stageIndex++;
        onStage(event.stage);
      }
    });
    child.stderr.resume(); child.stdin.on('error',()=>{});
    child.on('error',()=>{clearTimeout(timer);reject(Error('Could not start the Python backend.'))});
    child.on('close',code=>{
      clearTimeout(timer);
      if(capped||code!==0) return reject(Error('The background process stopped unexpectedly or returned too much data.'));
      try { const v=JSON.parse(output); if(!v.ok) throw Error(v.error||'Prediction failed.'); resolve(v); }
      catch(err){reject(err)}
    });
    child.stdin.end(JSON.stringify(input),'utf8');
  });
}
function preview(request) {
  const execute=()=>new Promise((resolve,reject)=>{
    if(!previewChild){
      const child=startPython('preview_worker.py'); previewChild=child;
      child.stderr.resume(); child.stdin.on('error',()=>{});
      child.stdout.setEncoding('utf8').on('data',chunk=>{
        if(child!==previewChild) return;
        receive+=chunk;
        if(receive.length>16000000){receive='';child.kill();return;}
        const nl=receive.indexOf('\n');
        if(nl<0 || !waiting) return;
        const raw=receive.slice(0,nl); receive=receive.slice(nl+1);
        const current=waiting; waiting=null; clearTimeout(current.timer);
        try{const v=JSON.parse(raw); if(!v.ok) throw Error(v.error||'Preview failed.'); current.resolve(v.data);}
        catch(error){current.reject(error);}
      });
      const fail=()=>{
        if(child!==previewChild) return;
        previewChild=null; receive=''; hasVolume=false; readyPair=null; roiArchive=null;
        if(waiting){const current=waiting; waiting=null;clearTimeout(current.timer);current.reject(Error('The preview process closed. Reload the image.'));}
      };
      child.on('error',fail); child.on('close',fail);
    }
    const timer=setTimeout(()=>{if(previewChild)previewChild.kill();},45000);
    waiting={resolve,reject,timer};
    previewChild.stdin.write(JSON.stringify(request)+'\n','utf8');
  });
  const next=previewQueue.then(execute);
  previewQueue=next.catch(()=>{});
  return next;
}
function trusted(e){
  if(!win || e.sender!==win.webContents || e.senderFrame?.url!==pathToFileURL(ui).href)
    throw Error('The window request was not authorized.');
}
function installChannels(){
  ipcMain.handle('viewer:completion-beep',e=>{trusted(e);shell.beep();});
  ipcMain.handle('viewer:ready', e=>{trusted(e);return {version, selections}});
  ipcMain.handle('viewer:pick',async(e,key)=>{
    trusted(e);
    if(!['stent_dir','coil_dir','dsa'].includes(key))throw Error('Unsupported selection.');
    if(runBusy)throw Error('Wait for the current prediction to finish.');
    const imaging=key==='dsa';
    const opts={title:imaging?'Load DSA':'Select Model Folder',buttonLabel:imaging?'Load':'Select',properties:[imaging?'openFile':'openDirectory']};
    if(imaging)opts.filters=[{name:'Preprocessed DSA (.nii.gz)',extensions:['gz']}];
    const current=imaging?(lastImage||imageRoot):selections[key];
    if(current&&existsSync(current))opts.defaultPath=current;
    const chosen=await dialog.showOpenDialog(win,opts);
    if(chosen.canceled||!chosen.filePaths[0]) return null;
    let selected=chosen.filePaths[0];
    if(imaging){
      if(loadingImage||activeSegmentation) throw Error('Wait for segmentation to finish.');
      selected=await resolveDsa(selected);
      loadingImage=true;
      try {
        const info=await preview({op:'dsa',path:selected});
        await clearPendingMask();
        lastImage=selected;hasVolume=true;readyPair=null;roiArchive=null;results=[];
        activeSegmentation={ticket:randomUUID(),image:selected,running:false};
        return {...info,segmentation:{ticket:activeSegmentation.ticket}};
      } finally { loadingImage=false; }
    }
    selections[key]=selected;
    return selected;
  });
  ipcMain.handle('viewer:segment',async(e,ticket)=>{
    trusted(e);
    const job=activeSegmentation;
    if(!hasVolume||loadingImage||!job||ticket!==job.ticket||job.running)
      throw Error('Segmentation is not available for the current image.');
    job.running=true;
    let mask=null;
    const report=(percent,stage)=>{
      if(!e.sender.isDestroyed())e.sender.send('viewer:segmentation-progress',{ticket,percent,stage});
    };
    try{
      const dir=await fs.mkdtemp(path.join(os.tmpdir(),'AneuDSAPilot-live-'));
      const file=path.join(dir,path.basename(job.image));
      mask={dir,file};
      report(1,'Starting segmentation');
      await segment({image_path:job.image,mask_path:file},report);
      if(job!==activeSegmentation)throw Error('The active image has changed. Load the DSA again.');
      const output=await preview({op:'mask',path:file});
      pendingMask=mask;
      readyPair={image_path:job.image,mask_path:file};
      report(98,'Preparing ROI views');
      try{
        const archive=await predict({...readyPair,output_dir:caseRoot},'roi_export_worker.py');
        useArchive(archive);
        await clearPendingMask();
        return {...output,outputFolder:archive.outputFolder,maxFrame:archive.maxFrame,reused:archive.reused};
      }catch(error){return {...output,archiveError:error.message};}
    }finally{
      if(mask&&mask!==pendingMask)await discardMask(mask);
      if(activeSegmentation===job)activeSegmentation=null;
    }
  });
  ipcMain.handle('viewer:region-frame',async(e,region,index)=>{
    trusted(e);
    const archive=roiArchive;
    if(!archive||loadingImage||!previewRegions.has(region)||!Number.isSafeInteger(index)||index<0)
      throw Error('The ROI preview for the current case is not ready.');
    const data=await preview({
      op:'region',region,index:region==='PeriWholeROI-3'?index:0,
      imagePath:path.join(archive.folder,region,'image',archive.name),
      labelPath:path.join(archive.folder,region,'label',archive.name)
    });
    if(archive!==roiArchive)throw Error('The active image has changed.');
    return data;
  });
  ipcMain.handle('viewer:thumbnails',(e,indices,overlay)=>{
    trusted(e);
    if(!hasVolume||!Array.isArray(indices)||!indices.length||indices.length>16||
       !indices.every(i=>Number.isSafeInteger(i)&&i>=0)||typeof overlay!=='boolean')throw Error('Invalid thumbnail parameters.');
    return preview({op:'thumbnails',indices,overlay});
  });
  ipcMain.handle('viewer:frames',(e,index,overlay)=>{
    trusted(e);
    if(!hasVolume||!Number.isSafeInteger(index)||typeof overlay!=='boolean')throw Error('Invalid preview parameters.');
    return preview({op:'frames',index,overlay});
  });
  ipcMain.handle('viewer:run-images',async e=>{
    trusted(e);
    if(runBusy||loadingImage||!readyPair)throw Error('Load a DSA image and wait for its matching ROI.');
    runBusy=true;results=[];
    try{
      const info=await predict({...readyPair,stent_dir:selections.stent_dir,coil_dir:selections.coil_dir},'feature_worker.py',stage=>{
        if(!e.sender.isDestroyed())e.sender.send('viewer:image-prediction-stage',stage);
      });
      results=info.rows;
      return {rows:results,maxFrame:info.maxFrame};
    }finally{runBusy=false;}
  });
  ipcMain.handle('viewer:save-roi',async e=>{
    trusted(e);
    if(runBusy||loadingImage||!readyPair)throw Error('Load a DSA image and wait for its matching ROI.');
    runBusy=true;
    try{
      const result=await predict({...readyPair,output_dir:caseRoot},'roi_export_worker.py');
      useArchive(result);
      await clearPendingMask();
      return result;
    }finally{runBusy=false;}
  });
  ipcMain.handle('viewer:save',async e=>{
    trusted(e);
    if(!results.length||runBusy)throw Error('There are no results to export.');
    const snapshot=results;
    const dest=await dialog.showSaveDialog(win,{title:'Export Prediction Results',buttonLabel:'Export',defaultPath:'AneuDSAPilot_results.csv',filters:[{name:'CSV',extensions:['csv']}]});
    if(dest.canceled||!dest.filePath)return false;
    const header='input_row,stent_prediction,stent_decision_score,raw_coil_diameter_mm,LTP_coil_diameter_mm';
    const data=snapshot.map((row,i)=>[i+1,...row].join(',')).join('\r\n');
    try{await fs.writeFile(dest.filePath,'\uFEFF'+header+'\r\n'+data+'\r\n',{flag:'wx',encoding:'utf8'});}
    catch(error){if(error.code==='EEXIST')throw Error('The destination file already exists. Choose a new filename.');throw error;}
    return true;
  });
}
app.setName('AneuDSAPilot');
app.setAppUserModelId('AneuDSAPilot.Desktop');
app.whenReady().then(()=>{
  installChannels();
  win=new BrowserWindow({width:1420,height:850,minWidth:760,minHeight:560,backgroundColor:'#091c32',title:'AneuDSAPilot '+version,
    icon:path.join(__dirname,'aneudsapilot.ico'),autoHideMenuBar:true,
    webPreferences:{preload:path.join(__dirname,'preload.cjs'),contextIsolation:true,sandbox:true,nodeIntegration:false,webSecurity:true,spellcheck:false}});
  win.webContents.setWindowOpenHandler(()=>({action:'deny'}));
  win.webContents.on('will-navigate',e=>e.preventDefault());
  win.webContents.on('will-attach-webview',e=>e.preventDefault());
  win.loadFile(ui);
});
app.on('window-all-closed',()=>app.quit());
app.on('before-quit',()=>{if(previewChild)previewChild.kill();if(segmentationChild)segmentationChild.kill();void clearPendingMask();});
