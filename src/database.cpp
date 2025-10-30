/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of database I/O operations.
 * Provides CRUD operations for labeled feature vectors stored in CSV format.
 * Handles file operations with error checking and maintains data integrity.
 */

 #include "database.h"
 #include <fstream>
 #include <sstream>
 #include <iostream>
 #include <iomanip>
 
 int writeFeatureToDatabase(const std::string &filename, const std::string &label,
                            const FeatureVector &features) {
   std::ofstream file(filename, std::ios::app);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file: " << filename << std::endl;
     return -1;
   }
   
   // Write CSV row with fixed precision for consistency
   file << label << ","
        << std::fixed << std::setprecision(6)
        << features.percent_filled << ","
        << features.aspect_ratio << ","
        << features.hu_moment_1 << ","
        << features.hu_moment_2 << ","
        << features.hu_moment_3 << ","
        << features.compactness << ","
        << features.extent << std::endl;
   
   file.close();
   return 0;
 }
 
 int readDatabase(const std::string &filename, std::vector<LabeledFeature> &database) {
   database.clear();
   
   std::ifstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file: " << filename << std::endl;
     return -1;
   }
   
   std::string line;
   bool first_line = true;
   int index = 0;
   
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
     LabeledFeature lf;
     
     // Extract label and all 7 features
     std::getline(ss, lf.label, ',');
     
     std::getline(ss, token, ',');
     lf.features.percent_filled = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.aspect_ratio = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.hu_moment_1 = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.hu_moment_2 = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.hu_moment_3 = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.compactness = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.extent = std::stod(token);
     
     lf.index = index++;
     database.push_back(lf);
   }
   
   file.close();
   return database.size();
 }
 
 int printDatabase(const std::vector<LabeledFeature> &database) {
   std::cout << "\n========== OBJECT DATABASE ==========" << std::endl;
   std::cout << "Total entries: " << database.size() << std::endl;
   std::cout << "=====================================" << std::endl;
   
   for (size_t i = 0; i < database.size(); i++) {
     std::cout << "\nEntry " << (i + 1) << ": " << database[i].label << std::endl;
     printFeatureVector(database[i].features, "");
   }
   
   std::cout << "====================================\n" << std::endl;
   return 0;
 }
 
 bool databaseExists(const std::string &filename) {
   std::ifstream file(filename);
   bool exists = file.good();
   file.close();
   return exists;
 }
 
 int createDatabase(const std::string &filename) {
   std::ofstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not create database file: " << filename << std::endl;
     return -1;
   }
   
   // Write CSV header row
   file << "label,percent_filled,aspect_ratio,hu_moment_1,hu_moment_2,hu_moment_3,compactness,extent" << std::endl;
   
   file.close();
   std::cout << "Created new database: " << filename << std::endl;
   return 0;
 }
 
 int getLabelCounts(const std::vector<LabeledFeature> &database,
                    std::map<std::string, int> &label_counts) {
   label_counts.clear();
   
   // Count occurrences of each label
   for (const auto &lf : database) {
     label_counts[lf.label]++;
   }
   
   return 0;
 }
 
 int deleteLabelFromDatabase(const std::string &filename, const std::string &label) {
   // Load entire database
   std::vector<LabeledFeature> database;
   int count = readDatabase(filename, database);
   
   if (count <= 0) {
     return -1;
   }
   
   // Rewrite database excluding target label
   std::ofstream file(filename);
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file for writing" << std::endl;
     return -1;
   }
   
   // Write header
   file << "label,percent_filled,aspect_ratio,hu_moment_1,hu_moment_2,hu_moment_3,compactness,extent" << std::endl;
   
   // Write entries except those with target label
   int deleted = 0;
   for (const auto &lf : database) {
     if (lf.label == label) {
       deleted++;
       continue;
     }
     
     file << lf.label << ","
          << std::fixed << std::setprecision(6)
          << lf.features.percent_filled << ","
          << lf.features.aspect_ratio << ","
          << lf.features.hu_moment_1 << ","
          << lf.features.hu_moment_2 << ","
          << lf.features.hu_moment_3 << ","
          << lf.features.compactness << ","
          << lf.features.extent << std::endl;
   }
   
   file.close();
   return deleted;
 }
 
 int deleteSampleByIndex(const std::string &filename, int index) {
   // Load entire database
   std::vector<LabeledFeature> database;
   int count = readDatabase(filename, database);
   
   if (count <= 0 || index < 0 || index >= count) {
     return -1;
   }
   
   // Rewrite database excluding entry at index
   std::ofstream file(filename);
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file for writing" << std::endl;
     return -1;
   }
   
   // Write header
   file << "label,percent_filled,aspect_ratio,hu_moment_1,hu_moment_2,hu_moment_3,compactness,extent" << std::endl;
   
   // Write all entries except the one at index
   for (int i = 0; i < count; i++) {
     if (i == index) continue;
     
     const auto &lf = database[i];
     file << lf.label << ","
          << std::fixed << std::setprecision(6)
          << lf.features.percent_filled << ","
          << lf.features.aspect_ratio << ","
          << lf.features.hu_moment_1 << ","
          << lf.features.hu_moment_2 << ","
          << lf.features.hu_moment_3 << ","
          << lf.features.compactness << ","
          << lf.features.extent << std::endl;
   }
   
   file.close();
   return 0;
 }
 
 int renameLabelInDatabase(const std::string &filename, 
                           const std::string &old_label,
                           const std::string &new_label) {
   // Load entire database
   std::vector<LabeledFeature> database;
   int count = readDatabase(filename, database);
   
   if (count <= 0) {
     return -1;
   }
   
   // Rewrite database with renamed labels
   std::ofstream file(filename);
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file for writing" << std::endl;
     return -1;
   }
   
   // Write header
   file << "label,percent_filled,aspect_ratio,hu_moment_1,hu_moment_2,hu_moment_3,compactness,extent" << std::endl;
   
   // Write entries with label replacement
   int renamed = 0;
   for (const auto &lf : database) {
     std::string label = lf.label;
     if (label == old_label) {
       label = new_label;
       renamed++;
     }
     
     file << label << ","
          << std::fixed << std::setprecision(6)
          << lf.features.percent_filled << ","
          << lf.features.aspect_ratio << ","
          << lf.features.hu_moment_1 << ","
          << lf.features.hu_moment_2 << ","
          << lf.features.hu_moment_3 << ","
          << lf.features.compactness << ","
          << lf.features.extent << std::endl;
   }
   
   file.close();
   return renamed;
 }
 
 int clearDatabase(const std::string &filename) {
   // Simply recreate database with only header
   return createDatabase(filename);
 }