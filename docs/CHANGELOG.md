# Changelog

## 0.0.43

- Add MambaClinix GPU segmentation with actual inference progress in a separate Windows project based on v0.0.40. Keep the other UI and device-planning logic.

## 0.0.40

- Shorten segmentation preview progress text while retaining percentage, workflow, and completion feedback.

## 0.0.39

- Display WholeROI instead of Prepare ROI in prediction status. Timing and calculation are unchanged.

## 0.0.38

- Remove the DSA, ROI, and MaxROI frame note below the prediction cards. Keep results and footer status.

## 0.0.37

- Hide the case-folder reuse notice. Keep new-save results, errors, and segmentation completion feedback.

## 0.0.36

- Remove the Demo playback badge and indicate beside the progress percentage that the mask was precomputed.

## 0.0.35

- Remove the ROI loaded footer text. Keep case-saving status and segmentation completion feedback.

## 0.0.34

- Update the automated-segmentation heading and ROI legend while explicitly indicating playback. Result sources, masks, and predictions are unchanged.

## 0.0.33

- Show dynamic planning progress, for example Predicting progress: 25%. Rename the action to Run embolization planning and retain the completion notice.

## 0.0.32

- Use English for Windows desktop controls, messages, settings, legends, and errors. Retain Times New Roman.

## 0.0.31

- Relabel the main action for embolization-device planning on the current DSA. Prediction is unchanged.

## 0.0.30

- Use Peri-3 consistently in the perianeurysmal legends and controls. Colors and expansion remain unchanged.

## 0.0.29

- Rearrange recommendation cards with the icon and heading above a centered result. Use Times New Roman for English text and numbers; predictions are unchanged.

## 0.0.28

- Show segmentation playback progress as an English percentage, for example Segmentation progress: 10%. Timing and ROI loading are unchanged.

## 0.0.27

- Keep only the title in the completion notice. Progress still identifies playback.

## 0.0.26

- Correct the horizontal orientation of MaxROI and PeriMaxROI-3 previews to match the DSA frame. Align images, ROI, and expansion without changing archives or predictions.

## 0.0.25

- Remove feature-table CSV prediction controls and settings from Windows. Keep image prediction, model directory settings, case saving, and result CSV export.

## 0.0.24

- Toggle between the 3-pixel expansion with or without the ROI. The expansion is #57d657 and the ROI is #a42525. Case files and predictions are unchanged.

- Load DSA and ROI at native resolution and zoom without smoothing. Grayscale windowing and thumbnails are unchanged.

## 0.0.23

- Double the display size of the stent and coil SVG icons and center them higher in the result cards, above the title and value.

## 0.0.22

- Remove repeated footer text during playback. Keep percentage progress, playback status, errors, and completion feedback.

## 0.0.21

- Use the supplied SVG paths and gradients instead of bitmap icons without changing display size.
- Keep the previous frame visible until the next image and mask have both decoded, avoiding loading flicker.

## 0.0.20

- Replace seconds with a percentage for playback progress. Show 100% when playback ends, then validate and load the ROI. Timing and case handling are unchanged.

## 0.0.19

- The projection slider shows the current and total frame counts, for example 063/133, based on the loaded sequence.

## 0.0.18

- Display the complete projection sequence in a scrollable left pane, with the image and frame number synchronized.
- Load thumbnails on demand. Scrolling the left pane does not move the window layout.

## 0.0.17

- Show MaxROI, PeriWholeROI-3, and PeriMaxROI-3 as single-image previews with a toggle for the translucent mask. Red marks the original ROI; cyan marks the expansion.

## 0.0.16

- Fit projection thumbnail cards to the images without vertical gaps, retaining frame numbers and uncropped images.

- Correct the vertical orientation of MaxROI and PeriMaxROI-3 previews to match the DSA. Horizontal orientation, saved files, and predictions are unchanged.

## 0.0.15

- Update the segmentation progress heading and retain the playback indication. Loading precomputed ROI masks is unchanged.

## 0.0.14

- Double the stent and coil icon dimensions without changing text size.

- Use vertical scrolling or dragging to navigate the projection list. Remove left and right arrows and keep thumbnail clicks.

- Right-drag up or down to zoom and middle-drag to pan. Side-by-side image and label views stay in sync and can reset to fit; the wheel still changes frames.

- Switch among MaxROI, PeriWholeROI-3, and PeriMaxROI-3 to view the current case's image and label side by side.
- PeriWholeROI-3 follows the current projection frame. Both MaxROI views stay on the maximum ROI frame. Red marks the original ROI and cyan the 3-pixel expansion.

## 0.0.13

- Scroll over the projection slider to navigate frames. Retain dragging and keyboard controls; the wheel does not scroll the page or move outside the sequence.

## 0.0.12

- Show a nonblocking toast centered near the top of the window and play a sound when playback or planning completes. Dismiss by clicking the content area or waiting 10 seconds.

## 0.0.11

- Use the supplied stent and coil artwork on prediction cards. Preserve the original artwork, app icon, and prediction behavior.

## 0.0.10

- Fit the primary image and thumbnails to their display areas without changing aspect ratio. Importing, scrolling, and playback no longer resize the preview.
- Replace the prediction button with progress based on actual processing stages; restore it on completion or failure.
- Show a completion dialog and play a system sound when ROI playback or embolization planning succeeds. Failed tasks do not show a completion notice.
- Restore dark blue and cyan while keeping the compact layout. DSA grayscale mapping and models are unchanged.

## 0.0.9

- Adapt the layout to the window. Thumbnails, images, progress, results, and controls fit on one screen by default; narrow windows move result cards below the image.
- Retain the blue and cyan palette with a lighter blue-gray background and fewer nested borders and repeated labels. Keep playback, result-source, and research-use notices.
- UI changes only. Pairing, saving, extraction, and prediction are unchanged.


## 0.0.8

- After displaying a binary ROI with the same filename, create a case folder with that name in the local data directory.
- WholeROI, MaxROI, PeriWholeROI-3, and PeriMaxROI-3 each contain image and label files with the original .nii.gz filename.
- When saving again, verify SHA-256 hashes for source and output files. Reuse identical files and never overwrite mismatches. Numbered download copies must match the original DSA byte for byte.
- After saving, prediction reads the WholeROI files in the current case folder.


## 0.0.7

- In this historical preview release, select a DSA from the configured image directory. Locate the binary ROI with the same name in the separate label directory, not in the image directory.
- Add ROI export for paired NIfTIs in a new folder. Label 1 is the aneurysm ROI and label 2 is the added 3-pixel ring.
- Export and prediction share maximum-frame selection, RAS orientation, and per-frame four-connected dilation. Selective feature extraction is unchanged.


## 0.0.6

- DSA + ROI prediction computes only the union of the two fixed models' inputs: 92 radiomics features and one MICD measurement. Unselected features and unused filters are skipped.
- Preprocessing, ROI rules, training Z-score parameters, and both models are unchanged.


## 0.0.5

- Add device prediction from the current DSA and saved ROI, retaining CSV prediction as a separate entry point.
- Reuse the research scripts to generate MaxROI, PeriWholeROI-3, PeriMaxROI-3, and MICD. Convert 2D inputs to RAS as before and use the original training normalization parameters.
- The stent model uses 83 fixed features; the framing-coil model uses nine WholeROI radiomics features and MICD in pixels. Do not re-estimate Z-score parameters from the current case or any test cohort.
- Automatic segmentation is still disabled. The 32.5-second delay is playback only; feature extraction and prediction run separately.


## 0.0.4

- Match identically named files in the specified 3D_images and 3D_labels directories.
- Show the 32.5-second segmentation playback after loading DSA, then read only the existing ROI and validate dimensions and affine.
- This release does not run automatic segmentation. Playback time is not inference time; prediction still uses CSV inputs.


## 0.0.3

- Rebuild the UI with React, TypeScript, Vite, and Electron native Windows dialogs.
- Retain the original Python inference and add a persistent local preview process, with no command prompt or listening port.
- Retain the dark three-column layout with 4/8 px corner radii, keyboard focus indicators, and status messages.
- Use the supplied image for application branding and the multisize Windows ICO.


## 0.0.2

- Dark blue three-column workspace with projection thumbnails, main image, and device recommendation cards.
- Local NIfTI preview supports wheel navigation and overlay of an existing mask on the same grid. It does not run segmentation.
- Predictions still come from the original standardized feature CSV; preview and results are not automatically linked.


## 0.0.1

- Separate the desktop UI and fixed-model inference into independent processes.
- Use system dialogs for feature CSVs, model directories, and export locations.
- Add a Windows launch entry point without a command window and display the version.
- Retain the existing prediction workflow without adding image or mask extraction.

## 0.0.0

- Local baseline before redesign: dual CSV inputs, fixed-model prediction, and result export.
