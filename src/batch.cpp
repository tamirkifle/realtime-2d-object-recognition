/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Implementation of batch processing for automated
 * training and evaluation from structured image folders.
 */

 #include "batch.h"
 #include "confusion_matrix_gui.h"
 #include "threshold.h"
 #include "morphology.h"
 #include "segmentation.h"
 #include "features.h"
 #include "recognition.h"
 #include "eigenspace.h"
 #include "gui.h"
 #include <iostream>
 #include <dirent.h>
 #include <algorithm>
 #include <set>
 #include <iomanip>
 
 std::string extractLabelFromFilename(const std::string &filename) {
   std::string name = filename;
   
   size_t dot_pos = name.find_last_of('.');
   if (dot_pos != std::string::npos) {
     name = name.substr(0, dot_pos);
   }
   
   size_t i = name.length();
   while (i > 0 && std::isdigit(name[i - 1])) {
     i--;
   }
   
   return name.substr(0, i);
 }
 
 int rotateImage90Increments(const cv::Mat &src, cv::Mat &dst, int num_rotations) {
   num_rotations = num_rotations % 4;
   
   if (num_rotations == 0) {
     dst = src.clone();
   } else if (num_rotations == 1) {
     cv::rotate(src, dst, cv::ROTATE_90_CLOCKWISE);
   } else if (num_rotations == 2) {
     cv::rotate(src, dst, cv::ROTATE_180);
   } else if (num_rotations == 3) {
     cv::rotate(src, dst, cv::ROTATE_90_COUNTERCLOCKWISE);
   }
   
   return 0;
 }
 
 int loadImagesFromDirectory(const std::string &directory_path,
                             std::vector<BatchImage> &images) {
   images.clear();
   
   DIR *dir = opendir(directory_path.c_str());
   if (!dir) {
     std::cerr << "Error: Cannot open directory: " << directory_path << std::endl;
     return -1;
   }
   
   struct dirent *entry;
   while ((entry = readdir(dir)) != nullptr) {
     std::string filename = entry->d_name;
     
     if (filename == "." || filename == "..") continue;
     
     std::string extension = "";
     size_t dot_pos = filename.find_last_of('.');
     if (dot_pos != std::string::npos) {
       extension = filename.substr(dot_pos);
       std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
     }
     
     if (extension != ".png" && extension != ".jpg" && 
         extension != ".jpeg" && extension != ".bmp") {
       continue;
     }
     
     std::string filepath = directory_path + "/" + filename;
     cv::Mat image = cv::imread(filepath);
     
     if (image.empty()) {
       std::cerr << "Warning: Could not load image: " << filepath << std::endl;
       continue;
     }
     
     BatchImage bi;
     bi.filepath = filepath;
     bi.filename = filename;
     bi.label = extractLabelFromFilename(filename);
     bi.image = image;
     
     images.push_back(bi);
   }
   
   closedir(dir);
   
   std::sort(images.begin(), images.end(),
             [](const BatchImage &a, const BatchImage &b) {
               return a.filename < b.filename;
             });
   
   return images.size();
 }
 
 int processImageForFeatures(cv::Mat &image, FeatureVector &features,
                             bool use_saturation,
                             int morph_close_size,
                             int morph_open_size,
                             float min_area_percent) {
   cv::Mat thresholded;
   thresholdPipeline(image, thresholded, use_saturation, -1);
   
   cv::Mat cleaned;
   morphCleanup(thresholded, cleaned, morph_close_size, morph_open_size);
   
   cv::Mat labels, stats, centroids;
   connectedComponents(cleaned, labels, stats, centroids);
   
   int total_pixels = image.rows * image.cols;
   int min_region_area = static_cast<int>(total_pixels * min_area_percent / 100.0);
   
   std::vector<int> valid_labels;
   filterRegionsByArea(labels, stats, min_region_area, valid_labels);
   
   if (valid_labels.empty()) {
     return -1;
   }
   
   std::vector<RegionStats> region_stats;
   extractRegionStats(labels, stats, centroids, valid_labels, region_stats);
   
   std::sort(region_stats.begin(), region_stats.end(),
             [](const RegionStats &a, const RegionStats &b) {
               return a.area > b.area;
             });
   
   RegionStats largest = region_stats[0];
   
   extractFeatures(labels, largest.label, largest.bbox, 
                  largest.centroid, largest.area, features);
   
   return 0;
 }
 
 int processTrainingFolder(const std::string &train_folder_path,
                          const std::string &output_folder_path,
                          BatchProcessingResult &result) {
   result.train_samples_processed = 0;
   result.success = false;
   
   std::vector<BatchImage> train_images;
   int count = loadImagesFromDirectory(train_folder_path, train_images);
   
   if (count <= 0) {
     std::cerr << "Error: No training images found in " << train_folder_path << std::endl;
     return -1;
   }
   
   std::cout << "\n========== BATCH TRAINING ==========" << std::endl;
   std::cout << "Loaded " << count << " training images" << std::endl;
   
   std::string database_path = output_folder_path + "/object_db.csv";
   result.database_path = database_path;
   
   createDatabase(database_path);
   
   std::set<std::string> labels_set;
   std::map<std::string, int> label_counts;
   
   for (auto &bi : train_images) {
     std::cout << "\nProcessing: " << bi.filename << " (label: " << bi.label << ")" << std::endl;
     
     FeatureVector features;
     int status = processImageForFeatures(bi.image, features, false, 5, 3, 0.5);
     
     if (status != 0) {
       std::cerr << "  Warning: Could not extract features from " << bi.filename << std::endl;
       continue;
     }
     
     writeFeatureToDatabase(database_path, bi.label, features);
     
     std::string base_filename = bi.filename.substr(0, bi.filename.find_last_of('.'));
     
     cv::Mat thresholded;
     thresholdPipeline(bi.image, thresholded, false, -1);
     
     cv::Mat cleaned;
     morphCleanup(thresholded, cleaned, 5, 3);
     
     cv::Mat labels, stats, centroids;
     connectedComponents(cleaned, labels, stats, centroids);
     
     int total_pixels = bi.image.rows * bi.image.cols;
     int min_region_area = static_cast<int>(total_pixels * 0.5 / 100.0);
     
     std::vector<int> valid_labels;
     filterRegionsByArea(labels, stats, min_region_area, valid_labels);
     
     if (!valid_labels.empty()) {
       std::vector<RegionStats> region_stats;
       extractRegionStats(labels, stats, centroids, valid_labels, region_stats);
       
       std::sort(region_stats.begin(), region_stats.end(),
                 [](const RegionStats &a, const RegionStats &b) {
                   return a.area > b.area;
                 });
       
       RegionStats largest = region_stats[0];
       
       cv::Moments moments = computeCentralMoments(labels, largest.label);
       double angle = computeOrientationAngle(moments);
       cv::RotatedRect obb = computeOrientedBoundingBox(labels, largest.label,
                                                         largest.centroid, angle);
       
       float minE1, maxE1, minE2, maxE2;
       computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
       
       std::cout << "  Angle: " << (angle * 180.0 / M_PI) << " deg"
                 << ", OBB: " << obb.size.width << "x" << obb.size.height << std::endl;
       
       cv::Mat clean_image;
       createBackgroundRemovedImage(bi.image, labels, largest.label, clean_image);
       
       cv::Mat embimage;
       prepEmbeddingImage(clean_image, embimage, largest.centroid.x,
                         largest.centroid.y, angle,
                         minE1, maxE1, minE2, maxE2, 0);
       
       for (int rotation = 0; rotation < 4; rotation++) {
         cv::Mat rotated_embimage;
         rotateImage90Increments(embimage, rotated_embimage, rotation);
         
         std::ostringstream embed_filename;
         embed_filename << output_folder_path << "/train_" << base_filename 
                        << "_r" << (rotation * 90) << ".jpg";
         
         cv::imwrite(embed_filename.str(), rotated_embimage);
         std::cout << "  Rotation " << (rotation * 90) << "°: Saved " 
                   << embed_filename.str() << " (" << rotated_embimage.cols 
                   << "x" << rotated_embimage.rows << ")" << std::endl;
         
         cv::Mat image_vector;
         prepareForEigenspace(rotated_embimage, image_vector);
         cv::Mat final_64x64 = image_vector.reshape(1, 64);
         final_64x64.convertTo(final_64x64, CV_8U);
         
         std::ostringstream debug_filename;
         debug_filename << output_folder_path << "/debug_64x64_" << base_filename 
                        << "_r" << (rotation * 90) << ".jpg";
         cv::imwrite(debug_filename.str(), final_64x64);
         std::cout << "    Saved 64x64: " << debug_filename.str() << std::endl;
       }
     } else {
       std::cerr << "  Warning: No valid regions found in " << bi.filename << std::endl;
     }
     
     labels_set.insert(bi.label);
     result.train_samples_processed++;
   }
   
   for (const auto &label : labels_set) {
     result.unique_labels.push_back(label);
   }
   
   std::cout << "Processed " << result.train_samples_processed << " training samples" << std::endl;
   std::cout << "Unique labels: " << result.unique_labels.size() << std::endl;
   std::cout << "====================================\n" << std::endl;
   
   result.success = true;
   return 0;
 }
 
 int processTestFolder(const std::string &test_folder_path,
                      const std::string &database_path,
                      const std::string &eigenspace_prefix,
                      const std::string &embedding_db_path,
                      const std::string &evaluation_path,
                      BatchProcessingResult &result) {
   result.test_samples_processed = 0;
   result.evaluation_path = evaluation_path;
   
   std::vector<BatchImage> test_images;
   int count = loadImagesFromDirectory(test_folder_path, test_images);
   
   if (count <= 0) {
     std::cerr << "Error: No test images found in " << test_folder_path << std::endl;
     return -1;
   }
   
   std::cout << "\n========== BATCH TESTING ==========" << std::endl;
   std::cout << "Loaded " << count << " test images" << std::endl;
   
   std::vector<LabeledFeature> database;
   readDatabase(database_path, database);
   
   if (database.empty()) {
     std::cerr << "Error: Database is empty!" << std::endl;
     return -1;
   }
   
   std::vector<double> std_devs;
   computeStandardDeviations(database, std_devs);
   
   EigenspaceData eigenspace;
   bool eigenspace_available = (loadEigenspace(eigenspace, eigenspace_prefix) == 0);
   
   std::vector<EmbeddingFeature> embedding_database;
   if (eigenspace_available) {
     loadEmbeddingDatabase(embedding_database, embedding_db_path);
   }
   
   std::vector<EvaluationResult> evaluation_results;
   
   std::cout << "\nClassifier availability:" << std::endl;
   std::cout << "  Baseline: YES (" << database.size() << " samples)" << std::endl;
   std::cout << "  Eigenspace: " << (eigenspace_available && !embedding_database.empty() ? 
                                     "YES" : "NO");
   if (eigenspace_available && !embedding_database.empty()) {
     std::cout << " (" << embedding_database.size() << " embeddings)";
   }
   std::cout << "\n" << std::endl;
   
   for (auto &bi : test_images) {
     std::cout << "Testing: " << bi.filename << " (true label: " << bi.label << ")" << std::endl;
     
     FeatureVector features;
     int status = processImageForFeatures(bi.image, features, false, 5, 3, 0.5);
     
     if (status != 0) {
       std::cerr << "  Warning: Could not extract features from " << bi.filename << std::endl;
       continue;
     }
     
     ClassificationResult baseline_result;
     classifyNearestNeighbor(features, database, std_devs, baseline_result);
     
     std::cout << "  Baseline: " << baseline_result.label 
               << " (d=" << baseline_result.distance << ")" << std::endl;
     
     recordEvaluation(evaluation_results, bi.label, baseline_result.label,
                     baseline_result.distance, baseline_result.confidence,
                     CLASSIFIER_BASELINE);
     
     if (eigenspace_available && !embedding_database.empty()) {
       std::cout << "  Eigenspace processing..." << std::endl;
       
       cv::Mat thresholded;
       thresholdPipeline(bi.image, thresholded, false, -1);
       
       cv::Mat cleaned;
       morphCleanup(thresholded, cleaned, 5, 3);
       
       cv::Mat labels, stats, centroids;
       connectedComponents(cleaned, labels, stats, centroids);
       
       int total_pixels = bi.image.rows * bi.image.cols;
       int min_region_area = static_cast<int>(total_pixels * 0.5 / 100.0);
       
       std::vector<int> valid_labels;
       filterRegionsByArea(labels, stats, min_region_area, valid_labels);
       
       std::cout << "    Found " << valid_labels.size() << " valid regions" << std::endl;
       
       if (!valid_labels.empty()) {
         std::vector<RegionStats> region_stats;
         extractRegionStats(labels, stats, centroids, valid_labels, region_stats);
         
         std::sort(region_stats.begin(), region_stats.end(),
                   [](const RegionStats &a, const RegionStats &b) {
                     return a.area > b.area;
                   });
         
         RegionStats largest = region_stats[0];
         
         cv::Moments moments = computeCentralMoments(labels, largest.label);
         double angle = computeOrientationAngle(moments);
         cv::RotatedRect obb = computeOrientedBoundingBox(labels, largest.label,
                                                           largest.centroid, angle);
         
         float minE1, maxE1, minE2, maxE2;
         computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
         
         cv::Mat clean_image;
         createBackgroundRemovedImage(bi.image, labels, largest.label, clean_image);
         
         cv::Mat embimage;
         prepEmbeddingImage(clean_image, embimage, largest.centroid.x,
                           largest.centroid.y, angle,
                           minE1, maxE1, minE2, maxE2, 0);
         
         cv::Mat image_vector;
         prepareForEigenspace(embimage, image_vector);
         
         cv::Mat projection;
         projectIntoEigenspace(image_vector, eigenspace, projection);
         
         std::string predicted_label;
         double distance;
         classifyEigenspace(projection, embedding_database, predicted_label, distance);
         
         double confidence = computeConfidence(distance / 100.0);
         
         std::cout << "    Eigenspace: " << predicted_label 
                   << " (d=" << distance << ")" << std::endl;
         
         recordEvaluation(evaluation_results, bi.label, predicted_label,
                         distance, confidence, CLASSIFIER_EIGENSPACE);
       } else {
         std::cerr << "    Eigenspace SKIPPED: No valid regions found!" << std::endl;
       }
     }
     
     result.test_samples_processed++;
   }
   
   saveEvaluationResults(evaluation_results, evaluation_path);
   
   std::cout << "\nProcessed " << result.test_samples_processed << " test samples" << std::endl;
   std::cout << "Evaluation results saved to: " << evaluation_path << std::endl;
   std::cout << "====================================\n" << std::endl;
   
   return 0;
 }
 
 int runBatchProcessing(const std::string &base_folder_path) {
   std::cout << "\n======================================" << std::endl;
   std::cout << "  BATCH PROCESSING MODE" << std::endl;
   std::cout << "======================================" << std::endl;
   std::cout << "Base folder: " << base_folder_path << std::endl;
   
   std::string train_folder = base_folder_path + "/train";
   std::string test_folder = base_folder_path + "/test";
   
   BatchProcessingResult result;
   
   int status = processTrainingFolder(train_folder, base_folder_path, result);
   if (status != 0 || !result.success) {
     showErrorDialog("Batch Processing Error",
                    "Failed to process training folder!",
                    "Check that train/ folder exists and contains images.");
     return -1;
   }
   
   std::string database_path = result.database_path;
   std::string eigenspace_prefix = base_folder_path + "/eigenspace";
   std::string embedding_db_path = base_folder_path + "/embedding_db.yml";
   std::string evaluation_path = base_folder_path + "/evaluation_results.csv";
   
   std::cout << "\n========== BUILDING EIGENSPACE ==========" << std::endl;
   
   std::vector<cv::Mat> training_images;
   
   DIR *dir = opendir(base_folder_path.c_str());
   if (dir) {
     struct dirent *entry;
     std::vector<std::string> train_files;
     
     while ((entry = readdir(dir)) != nullptr) {
       std::string filename = entry->d_name;
       if (filename.find("train_") == 0 && filename.find(".jpg") != std::string::npos) {
         train_files.push_back(base_folder_path + "/" + filename);
       }
     }
     closedir(dir);
     
     std::sort(train_files.begin(), train_files.end());
     
     std::cout << "Loading " << train_files.size() << " prepared training images..." << std::endl;
     
     for (const auto &filepath : train_files) {
       cv::Mat img = cv::imread(filepath);
       if (!img.empty()) {
         cv::Mat img_vector;
         prepareForEigenspace(img, img_vector);
         training_images.push_back(img_vector);
       }
     }
   }
   
   if (training_images.size() >= 2) {
     EigenspaceData eigenspace;
     buildEigenspace(training_images, eigenspace, NUM_EIGENVALUES);
     saveEigenspace(eigenspace, eigenspace_prefix);
     
     std::cout << "Building embeddings with 4 rotations per label..." << std::endl;
     std::vector<EmbeddingFeature> embedding_database;
     
     DIR *embed_dir = opendir(base_folder_path.c_str());
     if (embed_dir) {
       struct dirent *entry;
       std::vector<std::string> rotation_files;
       
       while ((entry = readdir(embed_dir)) != nullptr) {
         std::string filename = entry->d_name;
         if (filename.find("train_") == 0 && filename.find("_r") != std::string::npos && 
             filename.find(".jpg") != std::string::npos) {
           rotation_files.push_back(base_folder_path + "/" + filename);
         }
       }
       closedir(embed_dir);
       
       std::sort(rotation_files.begin(), rotation_files.end());
       
       for (const auto &filepath : rotation_files) {
         cv::Mat img = cv::imread(filepath);
         
         if (!img.empty()) {
           std::string filename = filepath.substr(filepath.find_last_of('/') + 1);
           
           size_t last_r_pos = filename.rfind("_r");
           if (last_r_pos == std::string::npos) continue;
           
           std::string label_with_number = filename.substr(6, last_r_pos - 6);
           std::string label = extractLabelFromFilename(label_with_number);
           
           cv::Mat img_vector;
           prepareForEigenspace(img, img_vector);
           
           cv::Mat projection;
           projectIntoEigenspace(img_vector, eigenspace, projection);
           
           EmbeddingFeature ef;
           ef.label = label;
           ef.embedding = projection.clone();
           embedding_database.push_back(ef);
           
           std::cout << "  Created embedding: " << label << " (from " << filename << ")" << std::endl;
         }
       }
     }
     
     saveEmbeddingDatabase(embedding_database, embedding_db_path);
     std::cout << "Eigenspace built with " << training_images.size() 
               << " images and " << embedding_database.size() 
               << " embeddings saved" << std::endl;
     
     std::cout << "\nEmbedding database contents:" << std::endl;
     std::map<std::string, int> embedding_counts;
     for (const auto &ef : embedding_database) {
       embedding_counts[ef.label]++;
     }
     for (const auto &pair : embedding_counts) {
       std::cout << "  " << pair.first << ": " << pair.second << " embeddings" << std::endl;
     }
     
   } else {
     std::cout << "Skipping eigenspace (need at least 2 training images)" << std::endl;
   }
   
   std::cout << "====================================\n" << std::endl;
   
   status = processTestFolder(test_folder, database_path, eigenspace_prefix,
                              embedding_db_path, evaluation_path, result);
   
   if (status != 0) {
     showErrorDialog("Batch Processing Error",
                    "Failed to process test folder!",
                    "Check that test/ folder exists and contains images.");
     return -1;
   }
   
   std::cout << "\n========== RESULTS SUMMARY ==========" << std::endl;
   std::cout << "Training samples: " << result.train_samples_processed << std::endl;
   std::cout << "Test samples: " << result.test_samples_processed << std::endl;
   std::cout << "Unique labels: " << result.unique_labels.size() << std::endl;
   std::cout << "Database: " << database_path << std::endl;
   std::cout << "Evaluations: " << evaluation_path << std::endl;
   std::cout << "====================================\n" << std::endl;
   
   std::vector<EvaluationResult> eval_results;
   loadEvaluationResults(evaluation_path, eval_results);
   
   if (!eval_results.empty()) {
     std::map<ClassifierType, int> classifier_counts;
     for (const auto &er : eval_results) {
       classifier_counts[er.classifier]++;
     }
     
     if (classifier_counts[CLASSIFIER_BASELINE] > 0) {
       std::vector<std::vector<int>> baseline_matrix;
       buildConfusionMatrix(eval_results, result.unique_labels, 
                           baseline_matrix, CLASSIFIER_BASELINE);
       printConfusionMatrix(baseline_matrix, result.unique_labels, "BASELINE");
     }
     
     if (classifier_counts[CLASSIFIER_EIGENSPACE] > 0) {
       std::vector<std::vector<int>> eigenspace_matrix;
       buildConfusionMatrix(eval_results, result.unique_labels, 
                           eigenspace_matrix, CLASSIFIER_EIGENSPACE);
       printConfusionMatrix(eigenspace_matrix, result.unique_labels, "EIGENSPACE");
     }
     
     std::cout << "\nDisplaying confusion matrix comparison..." << std::endl;
     displayConfusionMatrixComparison(eval_results, result.unique_labels, 
                                     "Batch Processing - Confusion Matrix Comparison");
   }
   
   std::cout << "\nBatch processing complete!" << std::endl;
   
   return 0;
 }