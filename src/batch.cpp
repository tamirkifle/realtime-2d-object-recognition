/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of batch processing orchestration.
 */

 #include "batch.h"
 #include "batch_training.h"
 #include "batch_testing.h"
 #include "batch_utils.h"
 #include "eigenspace.h"
 #include "evaluation.h"
 #include "confusion_matrix_gui.h"
 #include "gui.h"
 #include <iostream>
 #include <dirent.h>
 #include <algorithm>
 #include <map>
 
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