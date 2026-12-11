const {contextBridge,ipcRenderer}=require('electron');
contextBridge.exposeInMainWorld('aneu',{
  ready:()=>ipcRenderer.invoke('viewer:ready'),
  pick:(key)=>ipcRenderer.invoke('viewer:pick',key),
  segment:(ticket)=>ipcRenderer.invoke('viewer:segment',ticket),
  onSegmentationProgress:(listener)=>{
    const handler=(_event,progress)=>listener(progress);
    ipcRenderer.on('viewer:segmentation-progress',handler);
    return ()=>ipcRenderer.removeListener('viewer:segmentation-progress',handler);
  },
  regionFrame:(region,index)=>ipcRenderer.invoke('viewer:region-frame',region,index),
  thumbnails:(indices,overlay)=>ipcRenderer.invoke('viewer:thumbnails',indices,overlay),
  frames:(index,overlay)=>ipcRenderer.invoke('viewer:frames',index,overlay),
  onImagePredictionStage:(listener)=>{
    const handler=(_event,stage)=>listener(stage);
    ipcRenderer.on('viewer:image-prediction-stage',handler);
    return ()=>ipcRenderer.removeListener('viewer:image-prediction-stage',handler);
  },
  runImages:()=>ipcRenderer.invoke('viewer:run-images'),
  completionBeep:()=>ipcRenderer.invoke('viewer:completion-beep'),
  saveRoi:()=>ipcRenderer.invoke('viewer:save-roi'),
  save:()=>ipcRenderer.invoke('viewer:save')
});
