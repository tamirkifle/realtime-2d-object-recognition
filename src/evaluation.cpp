/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of evaluation utilities.
 * Handles recording classification results, building confusion matrices,
 * computing performance metrics, and managing evaluation data persistence
 * in CSV format for reporting and analysis.
 */

 #include "evaluation.h"
 #include <iostream>
 #include <fstream>
 #include <sstream>
 #include <iomanip>
 #include <algorithm>
 
 std::string classifierTypeToString(ClassifierType classifier) {
   switch (classifier) {
     case CLASSIFIER_BASELINE: return "baseline";
     case CLASSIFIER_EIGENSPACE: return "eigenspace";
     default: return "unknown";
   }
 }
 
 ClassifierType stringToClassifierType(const std::string &str) {
   if (str == "baseline") return CLASSIFIER_BASELINE;
   if (str == "eigenspace") return CLASSIFIER_EIGENSPACE;
   return CLASSIFIER_UNKNOWN;
 }
 
 int recordEvaluation(std::vector<EvaluationResult> &results,
                      const std::string &true_label,
                      const std::string &predicted_label,
                      double distance, double confidence,
                      ClassifierType classifier) {
   // Create and append evaluation result
   EvaluationResult er;
   er.true_label = true_label;
   er.predicted_label = predicted_label;
   er.distance = distance;
   er.confidence = confidence;
   er.classifier = classifier;
   results.push_back(er);
   return 0;
 }
 
 int buildConfusionMatrix(const std::vector<EvaluationResult> &results,
                          const std::vector<std::string> &labels,
                          std::vector<std::vector<int>> &confusion_matrix,
                          ClassifierType classifier) {
   int n = labels.size();
   confusion_matrix.clear();
   confusion_matrix.resize(n, std::vector<int>(n, 0));
   
   // Create label to index mapping
   std::map<std::string, int> label_to_index;
   for (size_t i = 0; i < labels.size(); i++) {
     label_to_index[labels[i]] = i;
   }
   
   // Populate confusion matrix
   for (const auto &result : results) {
     // Filter by classifier type
     if (result.classifier != classifier) continue;
     
     auto true_it = label_to_index.find(result.true_label);
     auto pred_it = label_to_index.find(result.predicted_label);
     
     // Increment matrix cell if both labels are valid
     if (true_it != label_to_index.end() && pred_it != label_to_index.end()) {
       int true_idx = true_it->second;
       int pred_idx = pred_it->second;
       confusion_matrix[true_idx][pred_idx]++;
     }
   }
   
   return 0;
 }
 
 int printConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                          const std::vector<std::string> &labels,
                          const std::string &classifier_name) {
   int n = labels.size();
   
   // Print header
   if (!classifier_name.empty()) {
     std::cout << "\n========== CONFUSION MATRIX (" << classifier_name << ") ==========" << std::endl;
   } else {
     std::cout << "\n========== CONFUSION MATRIX ==========" << std::endl;
   }
   std::cout << "Rows = True Label, Columns = Predicted Label\n" << std::endl;
   
   // Print column headers
   std::cout << std::setw(12) << " ";
   for (const auto &label : labels) {
     std::cout << std::setw(12) << label;
   }
   std::cout << std::endl;
   
   std::cout << std::string(12 + 12 * n, '-') << std::endl;
   
   // Print matrix rows with row labels
   for (int i = 0; i < n; i++) {
     std::cout << std::setw(12) << labels[i];
     for (int j = 0; j < n; j++) {
       std::cout << std::setw(12) << confusion_matrix[i][j];
     }
     std::cout << std::endl;
   }
   
   std::cout << "\n======================================" << std::endl;
   
   // Compute and display overall accuracy
   double accuracy = computeAccuracy(confusion_matrix);
   std::cout << "Overall Accuracy: " << std::fixed << std::setprecision(2) 
             << (accuracy * 100.0) << "%" << std::endl;
   std::cout << "======================================\n" << std::endl;
   
   return 0;
 }
 
 double computeAccuracy(const std::vector<std::vector<int>> &confusion_matrix) {
   int correct = 0;
   int total = 0;
   
   // Sum diagonal (correct predictions) and all elements (total)
   for (size_t i = 0; i < confusion_matrix.size(); i++) {
     for (size_t j = 0; j < confusion_matrix[i].size(); j++) {
       total += confusion_matrix[i][j];
       if (i == j) {
         correct += confusion_matrix[i][j];
       }
     }
   }
   
   if (total == 0) return 0.0;
   return static_cast<double>(correct) / total;
 }
 
 int saveEvaluationResults(const std::vector<EvaluationResult> &results,
                           const std::string &filename) {
   std::ofstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open file: " << filename << std::endl;
     return -1;
   }
   
   // Write CSV header
   file << "true_label,predicted_label,distance,confidence,classifier" << std::endl;
   
   // Write each evaluation result
   for (const auto &result : results) {
     file << result.true_label << ","
          << result.predicted_label << ","
          << std::fixed << std::setprecision(6)
          << result.distance << ","
          << result.confidence << ","
          << classifierTypeToString(result.classifier) << std::endl;
   }
   
   file.close();
   std::cout << "Saved " << results.size() << " evaluation results to " 
             << filename << std::endl;
   return 0;
 }
 
 int loadEvaluationResults(const std::string &filename,
                           std::vector<EvaluationResult> &results) {
   results.clear();
   
   std::ifstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open file: " << filename << std::endl;
     return -1;
   }
   
   std::string line;
   bool first_line = true;
   
   // Parse CSV file line by line
   while (std::getline(file, line)) {
     // Skip header row
     if (first_line) {
       first_line = false;
       continue;
     }
     
     if (line.empty()) continue;
     
     // Parse CSV fields
     std::stringstream ss(line);
     std::string token;
     EvaluationResult er;
     
     std::getline(ss, er.true_label, ',');
     std::getline(ss, er.predicted_label, ',');
     
     std::getline(ss, token, ',');
     er.distance = std::stod(token);
     
     std::getline(ss, token, ',');
     er.confidence = std::stod(token);
     
     std::getline(ss, token, ',');
     if (!token.empty()) {
       er.classifier = stringToClassifierType(token);
     } else {
       er.classifier = CLASSIFIER_BASELINE;  // Default for legacy data
     }
     
     results.push_back(er);
   }
   
   file.close();
   return results.size();
 }