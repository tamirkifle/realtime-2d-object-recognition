/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: GUI components for database management.
 * Provides visual dialogs for user interaction with object database,
 * enabling training label input and database browsing/editing without
 * manual CSV file manipulation.
 */

 #ifndef DATABASE_GUI_H
 #define DATABASE_GUI_H
 
 #include <string>
 
 /**
  * Prompts user for object label via GUI dialog.
  * Used during training to collect object names interactively.
  * Provides text input with visual feedback and validation.
  * 
  * @param mode Training mode ("baseline" or "eigenspace")
  * @return Label string entered by user (empty string if cancelled)
  */
 std::string promptForLabelGUI(const std::string &mode = "baseline");
 
 /**
  * Opens interactive database management GUI.
  * Provides full-featured interface for database operations:
  * - View all training samples grouped by label
  * - Navigate with UP/DOWN arrow keys
  * - Delete samples or entire labels (with confirmation)
  * - Rename labels across all samples
  * - Clear entire database
  * 
  * Changes are immediately saved to database file.
  * 
  * @param filename Path to CSV database file
  * @return 0 on success
  */
 int openDatabaseManagementGUI(const std::string &filename);
 
 #endif