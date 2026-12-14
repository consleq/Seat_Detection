/**
 * Firebase Cloud Firestore 前端連線設定（對應 restaurant-seats 專案）。
 *
 * 隔離開發說明：
 * - 目前 RESTAURANT_ID 設為 "ui_dev"，讀寫路徑為 restaurants/ui_dev/seats，
 *   與組員 Python 端預設寫入的 restaurants/test/seats 完全隔離。
 * - 日後要與組員實機鏡頭合體時，將 RESTAURANT_ID 改為 "test" 即可。
 */
export const firebaseConfig = {
  apiKey: "AIzaSyDGkE_CtyUsBU9w3Z-EhS3NSc7eq_HlvXE",
  authDomain: "restaurant-seats.firebaseapp.com",
  projectId: "restaurant-seats",
  storageBucket: "restaurant-seats.firebasestorage.app",
  messagingSenderId: "901962069590",
  appId: "1:901962069590:web:4e0532efe6c19a9fb76df7",
  measurementId: "G-J9P5P32XV0",
};

export const RESTAURANT_ID = "ui_dev";
export const VENUE_NAME = "社課實驗教室（UI 隔離開發）";

/**
 * [符合 SPEC.md Section 3] 允許進入管理員模式的團隊 Google 信箱白名單（全部小寫）。
 * - 留空陣列 []：任何已登入的 Google 帳號皆可開啟前端管理介面（實際寫入仍由 Firestore Rules 把關）。
 * - 填入組員 Gmail（例如 ["yourname@gmail.com"]）：前端與 Firestore Rules 雙重鎖定白名單。
 */
export const ADMIN_EMAILS = [
  
];
