const path=require('node:path');
const root=process.env.ANEUDSAPILOT_RESEARCH_ROOT || path.resolve(__dirname,'..','data','research');
module.exports={
  stent_dir:path.join(root,'Neutoform_Atlas','Result','Merge','Model_Merge','Merge','WholeROI-Rad_MaxROI-Rad_PeriROI-Rad','03_Linear_SVM'),
  coil_dir:path.join(root,'diameter','Data','Result','Merge_Reg_τ_Final_GPU','Model_Merge','WholeROI-Rad_MaxROI-Morp','R05_RBF_SVR')
};
