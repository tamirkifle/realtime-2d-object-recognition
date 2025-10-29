/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: GUI components for database management.
 * Provides visual dialogs for user interaction with the object database.
 */

 #ifndef DATABASE_GUI_H
 #define DATABASE_GUI_H
 
 #include <string>
 
 /**
  * Gets user input for object label via GUI dialog
  * @return Label string entered by user
  */
 std::string promptForLabelGUI();
 
 /**
  * Opens database management GUI
  * Provides interface to view, delete, rename, and clear database entries
  * @param filename Path to database file
  * @return 0 on success
  */
 int openDatabaseManagementGUI(const std::string &filename);
 
 #endif