/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of batch testing operations.
 * Processes test folder through both baseline and eigenspace classifiers,
 * extracting ground truth from filenames and recording all results for
 * confusion matrix generation and accuracy analysis.
 */

 #include "batch_testing.h"
 #include "batch_utils.h"
 #include "threshold.h"
 #include "morphology.h"
 #include "segmentation.h"
 #include "features.h"
 #include "database.h"
 #include "recognition.h"
 #include "evaluation.h"
 #include "eigenspace.h"
 #include <iostream>
 #include <algorithm>
 
 int processTestFolder(const std::string &test_folder_path,
                      const std::string &database_path,
                      const std::string &eigenspace_prefix,
                      const std::string &embedding_db_path,
                      const std::string &evaluation_path,
                      BatchProcessingResult &result) {
   result.test_samples_processed = 0;
   result.evaluation_path = evaluation_path;
   
   // Load all test images from folder
   std::vector<BatchImage> test_images;
   int count = loadImagesFromDirectory(test_folder_path, test_images);
   
   if (count <= 0) {
     std::cerr << "Error: No test images found in " << test_folder_path << std::endl;
     return -1;
   }
   
   std::cout << "\n========== BATCH TESTING ==========" << std::endl;
   std::cout << "Loaded " << count << " test images" << std::endl;
   
   // Load baseline database and compute standard deviations
   std::vector<LabeledFeature> database;
   readDatabase(database_path, database);
   
   if (database.empty()) {
     std::cerr << "Error: Database is empty!" << std::endl;
     return -1;
   }
   
   std::vector<double> std_devs;
   computeStandardDeviations(database, std_devs);
   
   // Attempt to load eigenspace if available
   EigenspaceData eigenspace;
   bool eigenspace_available = (loadEigenspace(eigenspace, eigenspace_prefix) == 0);
   
   // Load eigenspace embedding database if eigenspace available
   std::vector<EmbeddingFeature> embedding_database;
   if (eigenspace_available) {
     loadEmbeddingDatabase(embedding_database, embedding_db_path);
   }
   
   // Initialize evaluation results storage
   std::vector<EvaluationResult> evaluation_results;
   
   // Display available classifiers
   std::cout << "\nClassifier availability:" << std::endl;
   std::cout << "  Baseline: YES (" << database.size() << " samples)" << std::endl;
   std::cout << "  Eigenspace: " << (eigenspace_available && !embedding_database.empty() ? 
                                     "YES" : "NO");
   if (eigenspace_available && !embedding_database.empty()) {
     std::cout << " (" << embedding_database.size() << " embeddings)";
   }
   std::cout << "\n" << std::endl;
   
   // Process each test image
   for (auto &bi : test_images) {
     std::cout << "Testing: " << bi.filename << " (true label: " << bi.label << ")" << std::endl;
     
     // Step 1: Extract features for baseline classification
     FeatureVector features;
     int status = processImageForFeatures(bi.image, features, false, 5, 3, 0.5);
     
     if (status != 0) {
       std::cerr << "  Warning: Could not extract features from " << bi.filename << std::endl;
       continue;
     }
     
     // Step 2: Baseline classification
     ClassificationResult baseline_result;
     classifyNearestNeighbor(features, database, std_devs, baseline_result);
     
     std::cout << "  Baseline: " << baseline_result.label 
               << " (d=" << baseline_result.distance << ")" << std::endl;
     
     // Record baseline evaluation result
     recordEvaluation(evaluation_results, bi.label, baseline_result.label,
                     baseline_result.distance, baseline_result.confidence,
                     CLASSIFIER_BASELINE);
     
     // Step 3: Eigenspace classification (if available)
     if (eigenspace_available && !embedding_database.empty()) {
       std::cout << "  Eigenspace processing..." << std::endl;
       
       // Threshold and clean image
       cv::Mat thresholded;
       thresholdPipeline(bi.image, thresholded, false, -1);
       
       cv::Mat cleaned;
       morphCleanup(thresholded, cleaned, 5, 3);
       
       // Segment into regions
       cv::Mat labels, stats, centroids;
       connectedComponents(cleaned, labels, stats, centroids);
       
       // Filter regions by area
       int total_pixels = bi.image.rows * bi.image.cols;
       int min_region_area = static_cast<int>(total_pixels * 0.5 / 100.0);
       
       std::vector<int> valid_labels;
       filterRegionsByArea(labels, stats, min_region_area, valid_labels);
       
       std::cout << "    Found " << valid_labels.size() << " valid regions" << std::endl;
       
       if (!valid_labels.empty()) {
         // Extract region statistics
         std::vector<RegionStats> region_stats;
         extractRegionStats(labels, stats, centroids, valid_labels, region_stats);
         
         // Sort by area to get largest region
         std::sort(region_stats.begin(), region_stats.end(),
                   [](const RegionStats &a, const RegionStats &b) {
                     return a.area > b.area;
                   });
         
         RegionStats largest = region_stats[0];
         
         // Compute orientation and OBB
         cv::Moments moments = computeCentralMoments(labels, largest.label);
         double angle = computeOrientationAngle(moments);
         cv::RotatedRect obb = computeOrientedBoundingBox(labels, largest.label,
                                                           largest.centroid, angle);
         
         // Get extents from OBB
         float minE1, maxE1, minE2, maxE2;
         computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
         
         // Create clean image with background removed
         cv::Mat clean_image;
         createBackgroundRemovedImage(bi.image, labels, largest.label, clean_image);

         // Prepare embedding image
         cv::Mat embimage;
         prepEmbeddingImage(clean_image, embimage, largest.centroid.x,
                            largest.centroid.y, angle, minE1, maxE1, minE2,
                            maxE2, 0);

         // Generate 4 rotations and average embeddings (consistent with
         // training)
         std::vector<cv::Mat> rotation_embeddings;

         for (int rotation = 0; rotation < 4; rotation++) {
           cv::Mat rotated_embimage;
           rotateImage90Increments(embimage, rotated_embimage, rotation);

           // Prepare for eigenspace (resize to 64x64)
           cv::Mat image_vector;
           prepareForEigenspace(rotated_embimage, image_vector);

           // Project into eigenspace
           cv::Mat projection;
           projectIntoEigenspace(image_vector, eigenspace, projection);

           rotation_embeddings.push_back(projection);
         }

         // Average the 4 rotation embeddings
         cv::Mat averaged_embedding =
             cv::Mat::zeros(1, rotation_embeddings[0].cols, CV_32F);
         for (const auto &emb : rotation_embeddings) {
           averaged_embedding += emb;
         }
         averaged_embedding /= 4.0f;

         // Classify using averaged embedding
         std::string predicted_label;
         double distance;
         double confidence;
         classifyEigenspace(averaged_embedding, embedding_database,
                            predicted_label, distance, confidence);

         std::cout << "    Eigenspace: " << predicted_label 
                   << " (d=" << distance << ")" << std::endl;
         
         // Record eigenspace evaluation result
         recordEvaluation(evaluation_results, bi.label, predicted_label,
                         distance, confidence, CLASSIFIER_EIGENSPACE);
       } else {
         std::cerr << "    Eigenspace SKIPPED: No valid regions found!" << std::endl;
       }
     }
     
     result.test_samples_processed++;
   }
   
   // Save all evaluation results to CSV
   saveEvaluationResults(evaluation_results, evaluation_path);
   
   // Display completion summary
   std::cout << "\nProcessed " << result.test_samples_processed << " test samples" << std::endl;
   std::cout << "Evaluation results saved to: " << evaluation_path << std::endl;
   std::cout << "====================================\n" << std::endl;
   
   return 0;
 }