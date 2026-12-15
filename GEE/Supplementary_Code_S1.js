/*
SUPPLEMENTARY CODE S1 (Google Earth Engine, JavaScript)

PURPOSE
1. Field-plot standardisation and AGB density (Eq. 1): AGB_Mg_ha = AGB_Mg * 10000 / Sample_Area
2. Five contiguous longitude-based spatial folds (EPSG:4326, equal-width strips)
3. Sentinel-2 L2A preprocessing (SCL mask, bilinear resampling, May-Sep 2025)
4. Scene-level SCS+C topographic correction (Eq. 7)
5. Multi-temporal Sentinel-2 predictors (median bands, NDMI, NDVI mean/max)
6. Sentinel-1 VV, VH and VV/VH (linear power, Eq. 8) predictors
7. Area-weighted predictor extraction within circular plot footprints
8. Random Forest and Gradient Boosted Trees (fixed hyperparameters, no tuning)
9. Pooled spatial five-fold CV (primary) and random 70/30 split (secondary)
10. Table 2 (performance), Table 3 (AGB classes), Table 4 (forest-type groups)
11. Variable importance (models trained on the random-split training set)
12. Final RF and GBT AGB maps and RF-GBT disagreement surfaces (Eq. 9)

INVENTORY TABLE (asset) MUST CONTAIN
X, Y: plot centre, UTM Zone 36N (EPSG:32636)
Sample_Area: plot area in m2
AGB_Mg: plot-total aboveground biomass in Mg (tree-level allometric sum)
SamplePlotNo: plot identifier (exported only; not used in modelling)
FE: forest enterprise (exported only; not used in modelling)
Class_species: Broadleaved | Mixed | Pure coniferous

USAGE
Replace the two asset paths in Section 0 (and utmCrs if the plots are in another
UTM zone). All metrics are computed by the script; none are hard-coded.

NOTES
* R2 is 1 - SSE/SST throughout; the squared Pearson correlation is exported
  separately as R2_Pearson.
* Section 0 exposes two preprocessing switches (excludeWaterClass,
  minRegressionSamples). The defaults (false, 0) are the settings used for
  Tables 2-4, the maps and the predictors of Supplementary Table S2 (Code S3).
* Standard deviations of fold metrics (Section 20) are population SDs
  (ee.Reducer.stdDev).
*/

// ====
// 0. USER INPUTS
// ====
// Replace these two paths with your own Earth Engine assets.
var boundary = ee.FeatureCollection("projects/YOUR_PROJECT/assets/STUDY_AREA_BOUNDARY");
var table = ee.FeatureCollection("projects/YOUR_PROJECT/assets/FOREST_INVENTORY_PLOTS");

// General settings
var target = "AGB_Mg_ha";
var startDate = "2025-05-01";
var endDate = "2025-10-01";
var seed = 42;
var scale = 10;
var utmCrs = "EPSG:32636";
var driveFolder = "GEE_Exports";
var drivePrefix = "Hendek_Spatial5Fold"; // must match PREFIX in Code S2

// Spatial folds: five contiguous strips of equal width, defined on the
// longitude of the plot centre in EPSG:4326.
var foldCrs = "EPSG:4326";

// Random split
var trainFraction = 0.7;

// Sentinel-1: null = ascending + descending together
var orbitPass = null;

// NDMI
// true: NDMI = normalized difference of seasonal median B8 and B11
// false: NDMI = median of per-scene NDMI
var ndmiFromComposite = true;

// Forest type is taken from the inventory attribute Class_species
// (Broadleaved | Mixed | Pure coniferous). Mixed and pure coniferous plots form
// the "coniferous-containing" group of Table 4.
var runForestTypeAnalysis = true;
var forestTypeField = "Class_species";
var broadleafLabel = "Broadleaved";

// Predictor list
var predictorBands = [
  "B3", "B4", "B5", "B6", "B7", "B8", "B8A",
  "NDMI", "NDVI_mean", "NDVI_max",
  "VV", "VH", "VV_VH_ratio"
];

// Preprocessing switches
// excludeWaterClass = false: SCL classes 4, 5 and 6 are retained
//                     true: only SCL classes 4 and 5 are retained
// minRegressionSamples = 0: every scene is used; scenes without usable regression
//                           samples receive C = 0
//                      N > 0: scenes with fewer than N valid SCS+C regression samples are discarded
var excludeWaterClass = false;
var minRegressionSamples = 0;

// Sentinel-2 bands used for SCS+C
var s2Bands = ["B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11"];

// ----
// 1. INITIAL INVENTORY CHECKS
// ----
print("----");
print("SUPPLEMENTARY CODE S1");
print("Input inventory rows:", table.size());
print("Input property names:", table.first().propertyNames());
print("First inventory record:", table.first());
print("----");

// ----
// 2. STANDARDIZE FIELD PLOTS
// ----
// AGB_Mg_ha = AGB_Mg * 10000 / Sample_Area
// Circular footprint: radius = sqrt(Sample_Area / pi)
// No FE filtering is applied.

// Converts a numeric or text property to ee.Number (text must use "." decimals).
function toNumber(value) {
  var v = ee.Algorithms.If(
    ee.Algorithms.ObjectType(value).equals("String"),
    ee.Number.parse(value),
    value
  );
  return ee.Number(v);
}

var plots = table
  .filter(ee.Filter.notNull(["X", "Y", "Sample_Area", "AGB_Mg"]))
  .map(function (feature) {
    var x = toNumber(feature.get("X"));
    var y = toNumber(feature.get("Y"));
    var sampleArea = toNumber(feature.get("Sample_Area"));
    var agbMg = toNumber(feature.get("AGB_Mg"));
    var agbMgHa = agbMg.multiply(10000).divide(sampleArea);
    var radius = sampleArea.divide(Math.PI).sqrt();
    var point = ee.Geometry.Point([x, y], utmCrs);
    var plotGeometry = point.buffer(radius);
    return feature
      .set({
        X_utm: x,
        Y_utm: y,
        Sample_Area_m2: sampleArea,
        AGB_Mg_ha: agbMgHa
      })
      .setGeometry(plotGeometry);
  })
  .filter(ee.Filter.gt("Sample_Area_m2", 0))
  .filter(ee.Filter.gte("AGB_Mg_ha", 0));

// Boundary filter
var plotsInsideBoundary = plots.filterBounds(boundary);
print("Valid plots inside boundary:", plotsInsideBoundary.size());
print("Class species distribution:",
  plotsInsideBoundary.aggregate_histogram(forestTypeField));
print("Plot area distribution (m2):",
  plotsInsideBoundary.aggregate_histogram("Sample_Area_m2"));
print("Observed AGB minimum:", plotsInsideBoundary.aggregate_min(target));
print("Observed AGB maximum:", plotsInsideBoundary.aggregate_max(target));
print("Observed AGB mean:", plotsInsideBoundary.aggregate_mean(target));

// ----
// 3. FOREST GROUP
// ----
// Broadleaved: Class_species == Broadleaved
// Coniferous containing: Mixed + Pure coniferous
if (runForestTypeAnalysis) {
  plotsInsideBoundary = plotsInsideBoundary.map(function (feature) {
    var isBroadleaf = ee.String(feature.get(forestTypeField)).equals(broadleafLabel);
    return feature.set(
      "Forest_Group",
      ee.Algorithms.If(isBroadleaf, "Broadleaved", "Coniferous_containing")
    );
  });
  print("Forest group distribution:",
    plotsInsideBoundary.aggregate_histogram("Forest_Group"));
}

// ----
// 4. SPATIAL FIVE-FOLD ASSIGNMENT
// ----
// Five contiguous strips of equal width. Internal labels 0-4 (reported as Fold 1-5).
var boundaryBox = boundary.geometry().bounds(1, foldCrs);
var coords = ee.List(boundaryBox.coordinates().get(0));
var xmin = ee.Number(ee.List(coords.get(0)).get(0));
var xmax = ee.Number(ee.List(coords.get(2)).get(0));
var width = xmax.subtract(xmin);

var plotsWithFold = plotsInsideBoundary.map(function (feature) {
  var x = ee.Number(feature.geometry().centroid(1, foldCrs).coordinates().get(0));
  var fold = x.subtract(xmin).divide(width).multiply(5).floor().int().min(4);
  return feature.set("fold", fold);
});
print("Spatial fold counts:", plotsWithFold.aggregate_histogram("fold"));

// ----
// 5. DEM AND TERRAIN
// ----
var demCol = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM");
var demProj = demCol.first().select(0).projection();
var dem = demCol.filterBounds(boundary).mosaic().setDefaultProjection(demProj);
var terrain = ee.Algorithms.Terrain(dem);
var slopeRad = terrain.select("slope").multiply(Math.PI / 180);
var aspectRad = terrain.select("aspect").multiply(Math.PI / 180);
print("DEM native projection:", demProj);

// ----
// 6. SCS+C FUNCTION (Eq. 7)
// ----
// L_corr = L * [cos(slope) * cos(theta_z) + C] / [cos(i) + C],  C = b / a
// a (slope) and b (intercept) come from the linear regression of band
// reflectance on cos(i) over up to 1,000 random locations inside the study boundary.
// One shared sample is drawn per scene and used for all eight bands (B3-B8A, B11).
// If a scene has no usable sample, or the slope is effectively zero, C is set
// to 0 (plain SCS correction). With minRegressionSamples > 0, scenes with fewer
// valid samples are discarded instead.
function applySCSplusC(image) {
  // Solar geometry
  var zenith = ee.Number(image.get("MEAN_SOLAR_ZENITH_ANGLE")).multiply(Math.PI / 180);
  var azimuth = ee.Number(image.get("MEAN_SOLAR_AZIMUTH_ANGLE")).multiply(Math.PI / 180);
  var cosZ = ee.Image.constant(zenith.cos());
  var sinZ = ee.Image.constant(zenith.sin());
  var cosSlope = slopeRad.cos();
  var sinSlope = slopeRad.sin();

  // Local illumination cos(i)
  var cosi = cosZ
    .multiply(cosSlope)
    .add(sinZ.multiply(sinSlope).multiply(ee.Image.constant(azimuth).subtract(aspectRad).cos()))
    .rename("cosi");

  // Shared scene sample
  var sampled = image.select(s2Bands).addBands(cosi).sample({
    region: boundary.geometry(),
    scale: 30,
    numPixels: 1000,
    seed: seed,
    geometries: false,
    tileScale: 4
  });
  var sampleN = sampled.size();

  // Corrected bands
  var correctedList = s2Bands.map(function (bandName) {
    var original = image.select(bandName);

    // If there are too few valid regression samples, use C = 0.
    // This avoids null slope/intercept values from an empty regression.
    var enoughSamples = sampleN.gte(2);
    var fit = ee.Dictionary(
      ee.Algorithms.If(
        enoughSamples,
        sampled.reduceColumns({
          reducer: ee.Reducer.linearFit(),
          selectors: ["cosi", bandName]
        }),
        ee.Dictionary({})
      )
    );
    var a = ee.Number(
      ee.Algorithms.If(
        enoughSamples,
        fit.get("scale", 0),
        0
      )
    );
    var b = ee.Number(
      ee.Algorithms.If(
        enoughSamples,
        fit.get("offset", 0),
        0
      )
    );

    // C = b / a.
    // If the regression is unavailable or the slope is effectively zero,
    // use C = 0 (plain SCS correction).
    var c = ee.Number(
      ee.Algorithms.If(
        a.abs().gt(1e-8),
        b.divide(a),
        0
      )
    );

    // Numerator of Eq. 7: cos(slope) * cos(theta_z) + C
    var numerator = cosZ.multiply(cosSlope).add(c);

    // Denominator of Eq. 7: cos(i) + C
    var denominator = cosi.add(c);

    // Avoid division by zero.
    var safeDenominator = denominator.where(
      denominator.abs().lt(1e-8),
      1e-8
    );

    // Eq. 7: L_corr = L * numerator / denominator
    return original
      .multiply(numerator)
      .divide(safeDenominator)
      .rename(bandName);
  });

  var corrected = ee.ImageCollection.fromImages(correctedList).toBands().rename(s2Bands);

  // Pixels without valid input stay masked.
  var result = corrected.updateMask(image.select(s2Bands).mask().reduce(ee.Reducer.min()));

  // Optional discard rule for scenes with too few regression samples.
  result = ee.Image(
    ee.Algorithms.If(
      sampleN.gte(minRegressionSamples),
      result,
      result.updateMask(ee.Image(0))
    )
  );

  return result
    .copyProperties(image, ["system:time_start", "system:index", "MGRS_TILE"])
    .set("SCS_C_sample_n", sampleN);
}

// ----
// 7. SENTINEL-2 PREPROCESSING
// ----
var s2Props = ["system:time_start", "MEAN_SOLAR_ZENITH_ANGLE", "MEAN_SOLAR_AZIMUTH_ANGLE"];

// Bilinear resampling of the 20 m bands (B5 B6 B7 B8A B11). SCL stays nearest neighbour.
function resampleBilinear(image) {
  return image
    .select(s2Bands)
    .resample("bilinear")
    .addBands(image.select("SCL"))
    .copyProperties(image, s2Props);
}

// SCL mask: 4 = vegetation, 5 = bare soil, 6 = water.
// Class 6 is retained by default (excludeWaterClass = false).
function maskS2(image) {
  var scl = image.select("SCL");
  var clearMask = scl.eq(4).or(scl.eq(5));
  if (!excludeWaterClass) {
    clearMask = clearMask.or(scl.eq(6));
  }
  return image
    .select(s2Bands)
    .updateMask(clearMask)
    .divide(10000)
    .copyProperties(image, s2Props);
}

// NDVI / NDMI
function addS2Indices(image) {
  var ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI");
  var ndmi = image.normalizedDifference(["B8", "B11"]).rename("NDMI");
  return image.addBands([ndvi, ndmi]);
}

// ====
// 8. SENTINEL-2 COLLECTION
// ====
var s2 = ee
  .ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
  .filterBounds(boundary)
  .filterDate(startDate, endDate)
  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80))
  .map(resampleBilinear)
  .map(maskS2)
  .map(applySCSplusC)
  .map(addS2Indices);
print("Sentinel-2 scene count:", s2.size());

// ====
// 9. SENTINEL-2 TEMPORAL COMPOSITES
// ====
var s2Median = s2.select(s2Bands).median();
var ndmiLayer = ndmiFromComposite
  ? s2Median.normalizedDifference(["B8", "B11"]).rename("NDMI")
  : s2.select("NDMI").median().rename("NDMI");

// Optical predictors. B11 is used only for NDMI and is not itself a predictor.
var opticalMedian = s2Median
  .select(["B3", "B4", "B5", "B6", "B7", "B8", "B8A"])
  .addBands(ndmiLayer);

// NDVI mean and maximum
var ndviStats = s2
  .select("NDVI")
  .reduce(ee.Reducer.mean().combine(ee.Reducer.max(), "", true))
  .rename(["NDVI_mean", "NDVI_max"]);

// ====
// 10. SENTINEL-1
// ====
// Sentinel-1 GRD: IW mode, VV + VH, both orbit directions unless orbitPass is
// specified, seasonal median, no additional radiometric terrain flattening.
var s1Base = ee
  .ImageCollection("COPERNICUS/S1_GRD")
  .filterBounds(boundary)
  .filterDate(startDate, endDate)
  .filter(ee.Filter.eq("instrumentMode", "IW"))
  .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
  .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"));

var s1 = orbitPass === null
  ? s1Base
  : s1Base.filter(ee.Filter.eq("orbitProperties_pass", orbitPass));
print("Sentinel-1 scene count:", s1.size());

var s1Median = s1.select(["VV", "VH"]).median();

// VV/VH ratio: Sentinel-1 VV and VH are in dB; convert to linear power first.
var vvLinear = ee.Image(10).pow(s1Median.select("VV").divide(10));
var vhLinear = ee.Image(10).pow(s1Median.select("VH").divide(10));
var vvVhRatio = vvLinear
  .divide(vhLinear.max(ee.Image.constant(1e-10)))
  .rename("VV_VH_ratio");
var radar = s1Median.addBands(vvVhRatio);

// ----
// 11. FINAL PREDICTOR IMAGE
// ----
var predictorImage = opticalMedian
  .addBands(ndviStats)
  .addBands(radar)
  .select(predictorBands)
  .clip(boundary);
print("Predictor bands:", predictorImage.bandNames());

// ----
// 12. EXTRACT PLOT-LEVEL PREDICTORS
// ----
// Area-weighted mean within circular plot footprints.
var rawSamples = predictorImage.reduceRegions({
  collection: plotsWithFold,
  reducer: ee.Reducer.mean(),
  scale: scale,
  crs: utmCrs,
  tileScale: 4
});
print("Raw plot samples:", rawSamples.size());

var samples = rawSamples.filter(ee.Filter.notNull(predictorBands.concat([target])));
print("Complete predictor samples:", samples.size());
print("Dropped because of missing predictors:", rawSamples.size().subtract(samples.size()));
print("First model sample:", samples.first());

// ----
// 13. MODEL DEFINITIONS (fixed hyperparameters; no tuning)
// ----
function createRF() {
  return ee.Classifier.smileRandomForest({
    numberOfTrees: 500,
    variablesPerSplit: null, // sqrt(p)
    minLeafPopulation: 1,
    bagFraction: 0.632,
    maxNodes: null,
    seed: seed
  }).setOutputMode("REGRESSION");
}

function createGBT() {
  return ee.Classifier.smileGradientTreeBoost({
    numberOfTrees: 500,
    shrinkage: 0.03,
    samplingRate: 0.7,
    maxNodes: 32,
    loss: "LeastAbsoluteDeviation", // Earth Engine default, stated explicitly
    seed: seed
  }).setOutputMode("REGRESSION");
}

// ----
// 14. METRIC FUNCTIONS
// ----
// R2: 1 - SSE/SST (definition used throughout the manuscript)
// R2_Pearson: squared Pearson correlation (reference only)
function addErrors(fc) {
  return fc.map(function (feature) {
    var predicted = ee.Number(feature.get("predicted_Mg_ha"));
    var observed = ee.Number(feature.get(target));
    var residual = predicted.subtract(observed);
    return feature.set({
      observed_Mg_ha: observed,
      residual_Mg_ha: residual,
      abs_error_Mg_ha: residual.abs(),
      squared_error: residual.pow(2)
    });
  });
}

function computeMetrics(preds) {
  var n = preds.size();
  var rmse = ee.Number(preds.aggregate_mean("squared_error")).sqrt();
  var mae = ee.Number(preds.aggregate_mean("abs_error_Mg_ha"));
  var bias = ee.Number(preds.aggregate_mean("residual_Mg_ha"));
  var correlation = ee.Number(
    preds
      .reduceColumns(ee.Reducer.pearsonsCorrelation(), ["predicted_Mg_ha", "observed_Mg_ha"])
      .get("correlation")
  );
  var r2Pearson = correlation.pow(2);
  var observedMean = ee.Number(preds.aggregate_mean("observed_Mg_ha"));
  var withDeviation = preds.map(function (feature) {
    var deviation = ee.Number(feature.get("observed_Mg_ha")).subtract(observedMean);
    return feature.set("dev2", deviation.pow(2));
  });
  var sse = ee.Number(preds.aggregate_sum("squared_error"));
  var sst = ee.Number(withDeviation.aggregate_sum("dev2"));
  var r2SseSst = ee.Number(1).subtract(sse.divide(sst));
  return {
    n: n,
    R2: r2SseSst,
    R2_Pearson: r2Pearson,
    RMSE_Mg_ha: rmse,
    MAE_Mg_ha: mae,
    Bias_Mg_ha: bias,
    Mean_observed_Mg_ha: observedMean
  };
}

function metricFeature(preds, properties) {
  return ee.Feature(
    null,
    ee.Dictionary(computeMetrics(preds)).combine(ee.Dictionary(properties))
  );
}

// ----
// 15. MODEL EVALUATION FUNCTION
// ----
function assessModel(classifier, train, test, modelName, scheme) {
  var trained = classifier.train({
    features: train,
    classProperty: target,
    inputProperties: predictorBands
  });
  var preds = test.classify(trained, "predicted_Mg_ha");
  preds = addErrors(preds).map(function (feature) {
    return feature.set({
      Model: modelName,
      Scheme: scheme
    });
  });
  return {
    trained: trained,
    preds: preds
  };
}

// ----
// 16. EXPORT HELPERS
// ----
function exportTable(fc, name) {
  Export.table.toDrive({
    collection: fc,
    description: drivePrefix + "_" + name,
    fileNamePrefix: drivePrefix + "_" + name,
    folder: driveFolder,
    fileFormat: "CSV"
  });
}

function exportImage(image, name) {
  Export.image.toDrive({
    image: image.toFloat(),
    description: drivePrefix + "_" + name,
    fileNamePrefix: drivePrefix + "_" + name,
    folder: driveFolder,
    region: boundary.geometry(),
    scale: scale,
    crs: utmCrs,
    maxPixels: 1e13
  });
}

// ----
// 17. PRIMARY VALIDATION: POOLED SPATIAL FIVE-FOLD CV
// ----
var foldSummaries = [];
var pooledRF = null;
var pooledGBT = null;

for (var k = 0; k < 5; k++) {
  var train = samples.filter(ee.Filter.neq("fold", k));
  var test = samples.filter(ee.Filter.eq("fold", k));
  print("----");
  print("Fold " + (k + 1) + " train:", train.size());
  print("Fold " + (k + 1) + " held-out:", test.size());

  var rfEval = assessModel(createRF(), train, test, "RF", "Spatial_5fold_CV");
  var gbtEval = assessModel(createGBT(), train, test, "GBT", "Spatial_5fold_CV");

  // Fold metrics
  foldSummaries.push(
    metricFeature(rfEval.preds, {
      Fold: "Fold " + (k + 1),
      Model: "RF",
      Train_n: train.size(),
      Test_n: test.size()
    })
  );
  foldSummaries.push(
    metricFeature(gbtEval.preds, {
      Fold: "Fold " + (k + 1),
      Model: "GBT",
      Train_n: train.size(),
      Test_n: test.size()
    })
  );

  // Pooled out-of-fold predictions (must stay inside the loop)
  pooledRF = pooledRF === null ? rfEval.preds : pooledRF.merge(rfEval.preds);
  pooledGBT = pooledGBT === null ? gbtEval.preds : pooledGBT.merge(gbtEval.preds);
}

// ----
// 18. POOLED SPATIAL METRICS
// ----
print("----");
print("Pooled RF OOF n:", pooledRF.size());
print("Pooled GBT OOF n:", pooledGBT.size());
var pooledRFMetric = metricFeature(pooledRF, {
  Scheme: "Pooled_spatial_5fold_CV",
  Model: "RF"
});
var pooledGBTMetric = metricFeature(pooledGBT, {
  Scheme: "Pooled_spatial_5fold_CV",
  Model: "GBT"
});
print("Pooled RF metrics:", pooledRFMetric);
print("Pooled GBT metrics:", pooledGBTMetric);

// ----
// 19. POOLED OOF EXPORTS
// ----
// Only validation fields are exported. Predictor fields are intentionally excluded.
var predCols = [
  "SamplePlotNo",
  "FE",
  "AGB_Mg",
  "Sample_Area_m2",
  "X_utm",
  "Y_utm",
  "fold",
  "Model",
  "Scheme",
  "AGB_Mg_ha",
  "observed_Mg_ha",
  "predicted_Mg_ha",
  "residual_Mg_ha",
  "abs_error_Mg_ha"
];
if (runForestTypeAnalysis) {
  predCols.push("Forest_Group");
}
exportTable(pooledRF.select(predCols, null, false), "RF_Pooled_OOF_preds");
exportTable(pooledGBT.select(predCols, null, false), "GBT_Pooled_OOF_preds");

// ----
// 20. FOLD METRICS AND FOLD MEAN +/- SD
// ----
var foldSummaryFC = ee.FeatureCollection(foldSummaries);
exportTable(foldSummaryFC, "Fold_Metrics");

function summarizeFolds(summaries) {
  var metricNames = ["R2", "RMSE_Mg_ha", "MAE_Mg_ha", "Bias_Mg_ha"];
  var output = [];
  ["RF", "GBT"].forEach(function (modelName) {
    var filtered = summaries.filter(ee.Filter.eq("Model", modelName));
    metricNames.forEach(function (metricName) {
      var values = ee.List(filtered.aggregate_array(metricName));
      output.push(
        ee.Feature(null, {
          Model: modelName,
          Metric: metricName,
          Mean: ee.Number(values.reduce(ee.Reducer.mean())),
          StdDev: ee.Number(values.reduce(ee.Reducer.stdDev())) // population SD
        })
      );
    });
  });
  return ee.FeatureCollection(output);
}
exportTable(summarizeFolds(foldSummaryFC), "Fold_Mean_SD");

// ----
// 21. SECONDARY VALIDATION: RANDOM 70/30 SPLIT
// ----
var split = samples.randomColumn("rand", seed);
var rsTrain = split.filter(ee.Filter.lt("rand", trainFraction));
var rsTest = split.filter(ee.Filter.gte("rand", trainFraction));
print("----");
print("Random split train:", rsTrain.size());
print("Random split test:", rsTest.size());

var rsRF = assessModel(createRF(), rsTrain, rsTest, "RF", "Random split");
var rsGBT = assessModel(createGBT(), rsTrain, rsTest, "GBT", "Random split");

print("Random RF metrics:", metricFeature(rsRF.preds, {
  Scheme: "Random_split_test",
  Model: "RF"
}));
print("Random GBT metrics:", metricFeature(rsGBT.preds, {
  Scheme: "Random_split_test",
  Model: "GBT"
}));
exportTable(rsRF.preds.select(predCols, null, false), "RF_RandomSplit_preds");
exportTable(rsGBT.preds.select(predCols, null, false), "GBT_RandomSplit_preds");

// ----
// 22. TABLE 2
// ----
var table2 = ee.FeatureCollection([
  metricFeature(pooledGBT, { Scheme: "Pooled_spatial_5fold_CV", Model: "GBT" }),
  metricFeature(pooledRF, { Scheme: "Pooled_spatial_5fold_CV", Model: "RF" }),
  metricFeature(rsGBT.preds, { Scheme: "Random_split_test", Model: "GBT" }),
  metricFeature(rsRF.preds, { Scheme: "Random_split_test", Model: "RF" })
]);
print("----");
print("TABLE 2 - PERFORMANCE BY VALIDATION SCHEME:", table2);
exportTable(table2, "Table2_Performance");

// ----
// 23. TABLE 3: ERRORS BY OBSERVED AGB CLASS
// ----
var agbClasses = [
  { label: "0-100", lo: 0, hi: 100 },
  { label: "100-200", lo: 100, hi: 200 },
  { label: "200-300", lo: 200, hi: 300 },
  { label: ">300", lo: 300, hi: 1e6 }
];
var table3Features = [];
[["RF", pooledRF], ["GBT", pooledGBT]].forEach(function (modelPair) {
  var modelName = modelPair[0];
  var modelPreds = modelPair[1];
  agbClasses.forEach(function (classDef) {
    var subset = modelPreds.filter(
      ee.Filter.and(
        ee.Filter.gte("observed_Mg_ha", classDef.lo),
        ee.Filter.lt("observed_Mg_ha", classDef.hi)
      )
    );
    table3Features.push(
      metricFeature(subset, {
        Model: modelName,
        AGB_class_Mg_ha: classDef.label
      })
    );
  });
});
var table3 = ee.FeatureCollection(table3Features);
print("TABLE 3 - ERRORS BY OBSERVED AGB CLASS:", table3);
exportTable(table3, "Table3_AGB_Classes");

// ----
// 24. TABLE 4: FOREST-TYPE PERFORMANCE
// ----
if (runForestTypeAnalysis) {
  var table4Features = [];
  [["RF", pooledRF], ["GBT", pooledGBT]].forEach(function (modelPair) {
    var modelName = modelPair[0];
    var modelPreds = modelPair[1];
    ["Broadleaved", "Coniferous_containing"].forEach(function (groupName) {
      var subset = modelPreds.filter(ee.Filter.eq("Forest_Group", groupName));
      table4Features.push(
        metricFeature(subset, {
          Model: modelName,
          Forest_group: groupName
        })
      );
    });
  });
  var table4 = ee.FeatureCollection(table4Features);
  print("TABLE 4 - FOREST TYPE PERFORMANCE:", table4);
  exportTable(table4, "Table4_Forest_Type");
}

// ----
// 25. VARIABLE IMPORTANCE
// ----
// Importance scores come from the RF and GBT models trained on the random-split
// training subset and are normalised to percentages.
function importanceTable(trained, modelName) {
  var importance = ee.Dictionary(trained.explain().get("importance"));
  var total = ee.Number(importance.values().reduce(ee.Reducer.sum()));
  return ee.FeatureCollection(
    importance.keys().map(function (key) {
      var value = ee.Number(importance.get(key));
      return ee.Feature(null, {
        Model: modelName,
        Predictor: key,
        Importance_raw: value,
        Importance_pct: value.divide(total).multiply(100)
      });
    })
  );
}
var importanceFC = importanceTable(rsRF.trained, "RF")
  .merge(importanceTable(rsGBT.trained, "GBT"));
print("VARIABLE IMPORTANCE:", importanceFC);
exportTable(importanceFC, "Variable_Importance");

// ----
// 26. FINAL MODELS TRAINED ON ALL COMPLETE SAMPLES
// ----
var rfFinal = createRF().train({
  features: samples,
  classProperty: target,
  inputProperties: predictorBands
});
var gbtFinal = createGBT().train({
  features: samples,
  classProperty: target,
  inputProperties: predictorBands
});

// ----
// 27. FINAL AGB MAPS
// ----
var agbRF = predictorImage.classify(rfFinal).rename("AGB_Mg_ha_RF").clip(boundary);
var agbGBT = predictorImage.classify(gbtFinal).rename("AGB_Mg_ha_GBT").clip(boundary);
exportImage(agbRF, "AGB_Map_RF");
exportImage(agbGBT, "AGB_Map_GBT");

// ----
// 28. RF - GBT DISAGREEMENT (Eq. 9)
// ----
var meanPred = agbRF.add(agbGBT).divide(2);
var diffAbs = agbRF.subtract(agbGBT).abs().rename("Abs_diff_Mg_ha");
var diffPct = diffAbs
  .divide(meanPred)
  .multiply(100)
  .updateMask(meanPred.gt(0))
  .rename("Pct_diff");
exportImage(diffAbs.addBands(diffPct), "RF_GBT_Disagreement");

// ----
// 29. DISAGREEMENT STATISTICS
// ----
var diffStats = diffAbs.addBands(diffPct).reduceRegion({
  reducer: ee.Reducer.max().combine(ee.Reducer.percentile([99]), "", true),
  geometry: boundary.geometry(),
  scale: scale,
  maxPixels: 1e13,
  tileScale: 4
});
print("RF/GBT disagreement max and P99:", diffStats);

// ----
// 30. PREDICTED AGB RANGES
// ----
var predStats = agbRF.addBands(agbGBT).reduceRegion({
  reducer: ee.Reducer.min().combine(ee.Reducer.max(), "", true),
  geometry: boundary.geometry(),
  scale: scale,
  maxPixels: 1e13,
  tileScale: 4
});
print("Predicted AGB ranges:", predStats);

// ----
// 31. MAP DISPLAY
// ----
var agbVis = {
  min: 0,
  max: 550,
  palette: ["ffffcc", "a1dab4", "41b6c4", "2c7fb8", "253494"]
};
Map.centerObject(boundary, 11);
Map.addLayer(boundary, { color: "black" }, "Study Boundary");
Map.addLayer(agbRF, agbVis, "AGB Map RF");
Map.addLayer(agbGBT, agbVis, "AGB Map GBT");

// P99-clamped display layers (the P99 values are fetched from the server first)
diffStats.evaluate(function (stats) {
  var absP99 = stats["Abs_diff_Mg_ha_p99"];
  var pctP99 = stats["Pct_diff_p99"];
  var palette = ["ffffb2", "fd8d3c", "bd0026"];
  Map.addLayer(diffAbs.min(absP99), { min: 0, max: absP99, palette: palette },
    "RF - GBT Mg/ha (P99 clamp)", false);
  Map.addLayer(diffPct.min(pctP99), { min: 0, max: pctP99, palette: palette },
    "RF - GBT % (P99 clamp)", false);
});
