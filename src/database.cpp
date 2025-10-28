/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Implementation of object database functions for storing
 * and retrieving labeled feature vectors in CSV format.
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
   
   while (std::getline(file, line)) {
     if (first_line) {
       first_line = false;
       continue;
     }
     
     if (line.empty()) continue;
     
     std::stringstream ss(line);
     std::string token;
     LabeledFeature lf;
     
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
 
 std::string promptForLabel() {
   std::string label;
   std::cout << "\n=== TRAINING MODE ===" << std::endl;
   std::cout << "Enter object label/name: ";
   std::getline(std::cin, label);
   return label;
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
   
   file << "label,percent_filled,aspect_ratio,hu_moment_1,hu_moment_2,hu_moment_3,compactness,extent" << std::endl;
   
   file.close();
   std::cout << "Created new database: " << filename << std::endl;
   return 0;
 }