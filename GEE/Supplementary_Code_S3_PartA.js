// SUPPLEMENTARY CODE S3 - PART A (Google Earth Engine, JavaScript)
// Support-sensitivity experiment (Supplementary Table S2): predictor re-extraction.
// Append to Code S1: it uses plotsWithFold, predictorImage, predictorBands,
// scale, utmCrs and driveFolder defined there.
// ----
var s3Prefix = "Hendek_SupportSensitivity";

// Geometry for one support; dx, dy are offsets in metres (in the UTM CRS utmCrs).
function buildSupportFC(mode, dx, dy) {
  return plotsWithFold.map(function (f) {
    var x = ee.Number(f.get("X_utm")).add(dx);
    var y = ee.Number(f.get("Y_utm")).add(dy);
    var area = ee.Number(f.get("Sample_Area_m2"));
    var pt = ee.Geometry.Point([x, y], utmCrs);
    var geon;
    if (mode === "footprint") {
      geon = pt.buffer(area.divide(Math.PI).sqrt()); // circular footprint
    } else if (mode === "central_10m") {
      geon = pt; // 10 m pixel containing the centre
    } else if (mode === "window_30m") {
      geon = pt.buffer(15).bounds(1, utmCrs); // 30 x 30 m square window
    }
    return f.setGeometry(geon);
  });
}

var supports = [
  { name: "baseline_footprint", mode: "footprint", dx: 0, dy: 0 },
  { name: "central_10m", mode: "central_10m", dx: 0, dy: 0 },
  { name: "window_30m", mode: "window_30m", dx: 0, dy: 0 },
  { name: "shift_5m_E", mode: "footprint", dx: 5, dy: 0 },
  { name: "shift_5m_W", mode: "footprint", dx: -5, dy: 0 },
  { name: "shift_5m_N", mode: "footprint", dx: 0, dy: 5 },
  { name: "shift_5m_S", mode: "footprint", dx: 0, dy: -5 }
];

// Identifier columns are exported so that Part B can align plots by key.
var keepCols = [
  "SamplePlotNo",
  "FE",
  "X_utm",
  "Y_utm",
  "Sample_Area_m2",
  "fold",
  "AGB_Mg_ha"
].concat(predictorBands);

supports.forEach(function (s) {
  var fc = buildSupportFC(s.mode, s.dx, s.dy);
  var extracted = predictorImage
    .reduceRegions({
      collection: fc,
      reducer: ee.Reducer.mean(),
      scale: scale,
      crs: utmCrs,
      tileScale: 4
    })
    .filter(ee.Filter.notNull(predictorBands));

  // Plots with missing predictors are dropped by the filter above (an isolated
  // plot can lose its central 10 m pixel to the cloud mask). Part B analyses only
  // the plots common to all supports and reports their number.
  print(s.name + " plots with complete predictors:", extracted.size());

  Export.table.toDrive({
    collection: extracted.select(keepCols, null, false),
    description: s3Prefix + "_" + s.name,
    fileNamePrefix: s3Prefix + "_" + s.name,
    folder: driveFolder,
    fileFormat: "CSV"
  });
});
print("Code S3 (Part A): 7 support-extraction tasks queued in the Tasks tab.");
